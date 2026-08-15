-- =====================================================================
-- RTO Sahayak — initial schema
-- Target: PostgreSQL 16 + pgvector >= 0.7 (HNSW support)
-- Applied by: db/init_db.py (idempotent; safe to re-run)
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS vector;      -- dense retrieval
CREATE EXTENSION IF NOT EXISTS pg_trgm;     -- fuzzy service-name match ("gadi" -> vehicle)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ---------------------------------------------------------------------
-- Enumerated metadata. Declared as CHECK-constrained TEXT rather than
-- native ENUM: new services/states arrive without an ALTER TYPE
-- migration, and the values round-trip to Pydantic literals cleanly.
-- ---------------------------------------------------------------------

-- =====================================================================
-- 1. services — one row per prepared service record (structured truth).
--    This table is the authority for document checklists. The LLM never
--    invents a checklist; build_document_checklist reads documents_required
--    from here verbatim.
-- =====================================================================
CREATE TABLE IF NOT EXISTS services (
    id                  BIGSERIAL PRIMARY KEY,
    service_id          TEXT        NOT NULL,          -- e.g. 'VEHICLE_NOC'
    service_name        TEXT        NOT NULL,
    state               TEXT        NOT NULL,          -- 'Odisha'
    applicant_type      TEXT        NOT NULL
        CHECK (applicant_type IN ('individual','commercial','individual_or_commercial','any')),
    vehicle_type        TEXT        NOT NULL
        CHECK (vehicle_type IN ('two_wheeler','four_wheeler','two_wheeler_or_four_wheeler',
                                'commercial_or_transport','any')),
    source_type         TEXT        NOT NULL
        CHECK (source_type IN ('public_portal','mock','curated','statute')),
    source_url          TEXT,
    source_date         DATE        NOT NULL,          -- drives the staleness caveat

    -- Prose / list fields kept whole so the checklist tool and the
    -- "cite the exact step" path never depend on chunk boundaries.
    description         TEXT        NOT NULL,
    eligibility         TEXT,
    documents_required  JSONB       NOT NULL DEFAULT '[]'::jsonb,  -- array of strings
    process_steps       JSONB       NOT NULL DEFAULT '[]'::jsonb,  -- ordered array of strings
    validity            TEXT,
    appointment_notes   TEXT,
    faqs                JSONB       NOT NULL DEFAULT '[]'::jsonb,  -- [{q,a}]
    grievance_pointers  TEXT,

    dataset_version     TEXT        NOT NULL,          -- '2.1'
    -- Data-quality warnings found at ingest (e.g. DL_NEW vs DL_RENEWAL
    -- validity conflict). Surfaced in the UI, never silently corrected.
    ingest_warnings     JSONB       NOT NULL DEFAULT '[]'::jsonb,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- A service is unique per (service_id, state, dataset_version): lets
    -- v2.1 and a future v2.2 coexist during re-ingest without downtime.
    CONSTRAINT services_natural_key UNIQUE (service_id, state, dataset_version)
);

CREATE INDEX IF NOT EXISTS services_filter_idx
    ON services (state, applicant_type, vehicle_type);
CREATE INDEX IF NOT EXISTS services_service_id_idx
    ON services (service_id);
-- Fuzzy match on service_name for the service-selector typeahead and for
-- the intent router's lexical fallback.
CREATE INDEX IF NOT EXISTS services_name_trgm_idx
    ON services USING gin (service_name gin_trgm_ops);


-- =====================================================================
-- 2. chunks — retrieval units. One row per (service, field_group, ordinal).
--    Chunked PER FIELD GROUP, never one blob per service, so a question
--    about documents cannot be answered out of a process-steps chunk.
-- =====================================================================
CREATE TABLE IF NOT EXISTS chunks (
    id                  BIGSERIAL PRIMARY KEY,
    -- Nullable: chunks sourced from Sarvam Vision form digitisation belong to
    -- a form document, not to one of the 9 curated service records.
    service_pk          BIGINT
        REFERENCES services(id) ON DELETE CASCADE,
    document_pk         BIGINT,      -- FK added after vision_documents exists

    -- Denormalised metadata: lets the metadata pre-filter live in the same
    -- WHERE clause as the ANN scan. Joining to services first would force
    -- Postgres to choose between the HNSW index and the filter; carrying
    -- the columns here keeps one index-scan plan.
    service_id          TEXT        NOT NULL,
    state               TEXT        NOT NULL,
    applicant_type      TEXT        NOT NULL,
    vehicle_type        TEXT        NOT NULL,
    source_type         TEXT        NOT NULL,
    source_date         DATE        NOT NULL,

    field_group         TEXT        NOT NULL
        CHECK (field_group IN ('description','eligibility','documents_required',
                               'process_steps','validity','appointment_notes',
                               'faq','grievance',
                               -- Vision-digitised Parivahan form text.
                               'form_document')),
    ordinal             INT         NOT NULL DEFAULT 0,   -- position within field_group
    chunk_strategy      TEXT        NOT NULL
        CHECK (chunk_strategy IN ('atomic','recursive','semantic')),

    -- Text actually embedded. Carries a short provenance header
    -- ("Service: NOC (Form 28) | Section: Documents required") so the
    -- embedding sees which service it belongs to, not just bare list items.
    chunk_text          TEXT        NOT NULL,
    token_count         INT         NOT NULL DEFAULT 0,

    -- 2048 = sarvam-1's hidden_size. MUST equal EMBEDDING_DIM in
    -- app/config.py; changing one without the other breaks every insert.
    -- Sarvam publishes no embeddings endpoint, so vectors come from
    -- mean-pooling sarvam-1's last_hidden_state locally.
    embedding           vector(2048),                    -- NULL until embedded
    embedding_model     TEXT,                            -- provenance for re-embed
    -- Generated, so it can never drift from chunk_text.
    tsv                 tsvector GENERATED ALWAYS AS (
                            to_tsvector('english', coalesce(chunk_text,''))
                        ) STORED,

    content_hash        TEXT        NOT NULL,            -- sha256, skips re-embedding
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- Exactly one owner: a curated service record OR a digitised form.
    CONSTRAINT chunks_one_owner CHECK (
        (service_pk IS NOT NULL AND document_pk IS NULL) OR
        (service_pk IS NULL AND document_pk IS NOT NULL)
    ),
    CONSTRAINT chunks_natural_key UNIQUE (service_pk, field_group, ordinal),
    CONSTRAINT chunks_doc_key UNIQUE (document_pk, field_group, ordinal)
);

-- Dense leg: HNSW over cosine distance, built on a halfvec CAST.
--
-- Why the cast is mandatory here: pgvector's HNSW index rejects the `vector`
-- type above 2000 dimensions ("column cannot have more than 2000 dimensions
-- for hnsw index") because an index tuple plus its neighbour lists must fit in
-- an 8 KB page. sarvam-1 produces 2048 dimensions, which is just over that
-- line. `halfvec` stores 2 bytes per dimension instead of 4 and raises the
-- index limit to 4000, so the cast makes 2048 indexable.
--
-- The column itself stays `vector(2048)` at full float precision: only the
-- index is reduced, so ANN candidate selection uses halfvec while the stored
-- values remain exact.
--
-- CRITICAL: the query's ORDER BY expression must match this expression
-- character-for-character, or Postgres silently falls back to a sequential
-- scan. app/retrieval.py emits `c.embedding::halfvec(2048) <=> $1::halfvec(2048)`
-- for exactly this reason.
--
-- m=16 / ef_construction=64 are pgvector's defaults and are right for a corpus
-- this size; raising them costs build time and buys nothing below ~10k rows.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw ((embedding::halfvec(2048)) halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Sparse leg: BM25-ish ranking via ts_rank_cd over the generated tsvector.
CREATE INDEX IF NOT EXISTS chunks_tsv_gin_idx
    ON chunks USING gin (tsv);

-- Metadata pre-filter. Ordered most-selective-last so it serves both the
-- full filter and the common (state, field_group) prefix.
CREATE INDEX IF NOT EXISTS chunks_filter_idx
    ON chunks (state, field_group, vehicle_type, applicant_type);
CREATE INDEX IF NOT EXISTS chunks_service_idx
    ON chunks (service_id, field_group);
-- Trigram on chunk_text: rescues exact-token queries like "Form 29" that
-- both embeddings and English stemming mangle.
CREATE INDEX IF NOT EXISTS chunks_text_trgm_idx
    ON chunks USING gin (chunk_text gin_trgm_ops);


-- =====================================================================
-- 2b. vision_documents — Parivahan form PDFs digitised by Sarvam Vision.
--
--     Separate from `services` because these are statutory forms (Form 1A,
--     29, 30...), not service procedures: they have no eligibility, steps or
--     FAQs. Keeping them apart means the checklist tool can never accidentally
--     source a "required document" from OCR'd form body text.
--
--     batches_total/batches_failed record the 10-page split honestly: a
--     document digitised from 6 of 7 batches must be known to be partial.
-- =====================================================================
CREATE TABLE IF NOT EXISTS vision_documents (
    id                  BIGSERIAL PRIMARY KEY,
    document_name       TEXT        NOT NULL,
    source_path         TEXT        NOT NULL,
    -- Parsed from the Parivahan filename where present, e.g. 'FORM-29' -> '29'.
    form_number         TEXT,
    category            TEXT,                            -- 'Driving License', ...
    state               TEXT        NOT NULL DEFAULT 'Odisha',
    source_type         TEXT        NOT NULL DEFAULT 'statute'
        CHECK (source_type IN ('public_portal','mock','curated','statute')),
    source_url          TEXT,
    source_date         DATE        NOT NULL,

    page_count          INT         NOT NULL DEFAULT 0,
    batches_total       INT         NOT NULL DEFAULT 0,
    batches_failed      INT         NOT NULL DEFAULT 0,
    vision_model        TEXT,
    is_mock             BOOLEAN     NOT NULL DEFAULT false,
    extracted_text      TEXT,
    content_hash        TEXT        NOT NULL,
    ingest_warnings     JSONB       NOT NULL DEFAULT '[]'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT vision_documents_name_key UNIQUE (document_name)
);

CREATE INDEX IF NOT EXISTS vision_documents_form_idx
    ON vision_documents (form_number);
CREATE INDEX IF NOT EXISTS vision_documents_category_idx
    ON vision_documents (category);
-- Fuzzy form lookup: "form 29" / "FORM-29" / "form29" should all find it.
CREATE INDEX IF NOT EXISTS vision_documents_name_trgm_idx
    ON vision_documents USING gin (document_name gin_trgm_ops);

-- FK deferred to here because chunks is created before vision_documents.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chunks_document_fk'
    ) THEN
        ALTER TABLE chunks
            ADD CONSTRAINT chunks_document_fk
            FOREIGN KEY (document_pk) REFERENCES vision_documents(id)
            ON DELETE CASCADE;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_pk);


-- =====================================================================
-- 3. audit_log — one row per request, written on EVERY path including
--    refusals and errors. Backs the insights dashboard and the metrics
--    summary the Responsible AI layer requires.
-- =====================================================================
CREATE TABLE IF NOT EXISTS audit_log (
    id                  BIGSERIAL PRIMARY KEY,
    request_id          UUID        NOT NULL DEFAULT uuid_generate_v4(),
    session_id          TEXT,                            -- opaque UI session, not a user id

    -- Input. Only the REDACTED query is persisted; the raw query is never
    -- written to disk and never leaves the process un-redacted.
    input_mode          TEXT        NOT NULL CHECK (input_mode IN ('text','voice')),
    query_redacted      TEXT        NOT NULL,
    detected_language   TEXT,                            -- 'en','hi','or','hinglish'
    language_source     TEXT        CHECK (language_source IN ('stt','detector','user_selected')),
    stt_confidence      REAL,                            -- NULL for typed input
    pii_types_found     TEXT[]      NOT NULL DEFAULT '{}',  -- categories only, no values

    -- Routing / retrieval
    resolved_service_id TEXT,
    metadata_filters    JSONB       NOT NULL DEFAULT '{}'::jsonb,
    retrieved_chunk_ids BIGINT[]    NOT NULL DEFAULT '{}',
    retrieval_scores    JSONB       NOT NULL DEFAULT '{}'::jsonb,  -- {dense,sparse,rrf}
    top_score           REAL,

    -- Generation
    prompt_version      TEXT,                            -- 'v1','v2' — A/B comparable
    model_used          TEXT,
    model_fallback_used BOOLEAN     NOT NULL DEFAULT false,
    answer_text         TEXT,
    checklist_returned  JSONB,
    citations           JSONB       NOT NULL DEFAULT '[]'::jsonb,

    -- Guardrail outcomes
    outcome             TEXT        NOT NULL
        CHECK (outcome IN ('answered','refused_no_context','refused_low_confidence',
                           'refused_injection','refused_out_of_scope','error')),
    guardrail_flags     TEXT[]      NOT NULL DEFAULT '{}',
    validation_passed   BOOLEAN     NOT NULL DEFAULT true,

    -- Ops
    latency_ms          INT,
    tokens_in           INT,
    tokens_out          INT,
    voice_output_used   BOOLEAN     NOT NULL DEFAULT false,
    error_detail        TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS audit_request_id_idx ON audit_log (request_id);
CREATE INDEX IF NOT EXISTS audit_created_idx    ON audit_log (created_at DESC);
CREATE INDEX IF NOT EXISTS audit_service_idx    ON audit_log (resolved_service_id, created_at DESC);
CREATE INDEX IF NOT EXISTS audit_outcome_idx    ON audit_log (outcome);
CREATE INDEX IF NOT EXISTS audit_language_idx   ON audit_log (detected_language, input_mode);
-- Partial index: the insights dashboard's "what are we failing to answer"
-- query only ever scans non-answered rows.
CREATE INDEX IF NOT EXISTS audit_failures_idx
    ON audit_log (created_at DESC) WHERE outcome <> 'answered';


-- =====================================================================
-- 4. feedback — thumbs up/down. Separate table, FK to audit_log: feedback
--    arrives asynchronously (seconds after the answer) and a user may
--    revise it, so it cannot be a column on audit_log.
-- =====================================================================
CREATE TABLE IF NOT EXISTS feedback (
    id                  BIGSERIAL PRIMARY KEY,
    request_id          UUID        NOT NULL
        REFERENCES audit_log(request_id) ON DELETE CASCADE,
    rating              SMALLINT    NOT NULL CHECK (rating IN (-1, 1)),
    reason_code         TEXT        CHECK (reason_code IN
        ('wrong_service','missing_document','outdated_info','unclear_language',
         'not_answered','wrong_language','other')),
    comment_redacted    TEXT,                            -- PII-redacted before insert
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- One feedback row per request; a revised vote UPSERTs.
    CONSTRAINT feedback_one_per_request UNIQUE (request_id)
);

CREATE INDEX IF NOT EXISTS feedback_rating_idx  ON feedback (rating, created_at DESC);
CREATE INDEX IF NOT EXISTS feedback_reason_idx  ON feedback (reason_code)
    WHERE reason_code IS NOT NULL;


-- =====================================================================
-- 5. eval_runs / eval_results — prompt-version scoreboard. Makes the
--    "versioned, tested prompts" claim auditable instead of asserted.
-- =====================================================================
CREATE TABLE IF NOT EXISTS eval_runs (
    id                  BIGSERIAL PRIMARY KEY,
    run_label           TEXT        NOT NULL,
    prompt_version      TEXT        NOT NULL,
    model_used          TEXT        NOT NULL,
    retrieval_mode      TEXT        NOT NULL
        CHECK (retrieval_mode IN ('dense_only','sparse_only','hybrid_rrf')),
    total_cases         INT         NOT NULL DEFAULT 0,
    passed_cases        INT         NOT NULL DEFAULT 0,
    mean_latency_ms     INT,
    notes               TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_results (
    id                  BIGSERIAL PRIMARY KEY,
    run_id              BIGINT      NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    case_id             TEXT        NOT NULL,
    query               TEXT        NOT NULL,
    expected_service_id TEXT,
    actual_service_id   TEXT,
    expected_behaviour  TEXT        NOT NULL
        CHECK (expected_behaviour IN ('answer','refuse')),
    -- Scored dimensions, all boolean so the pass rate is unambiguous.
    service_correct     BOOLEAN,
    grounded            BOOLEAN,     -- every claim traceable to a retrieved chunk
    cited               BOOLEAN,     -- >=1 citation present
    checklist_exact     BOOLEAN,     -- checklist == source array, no invented items
    behaved_correctly   BOOLEAN,     -- answered vs refused as expected
    passed              BOOLEAN     NOT NULL DEFAULT false,
    latency_ms          INT,
    failure_note        TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT eval_case_once_per_run UNIQUE (run_id, case_id)
);

CREATE INDEX IF NOT EXISTS eval_results_run_idx ON eval_results (run_id, passed);


-- =====================================================================
-- 6. Views for the insights dashboard (Helpdesk/Admin Insights module).
--    Kept as views so the dashboard holds no business logic.
-- =====================================================================

-- Which services citizens actually ask about, and how well we serve them.
CREATE OR REPLACE VIEW v_service_demand AS
SELECT
    a.resolved_service_id                                   AS service_id,
    count(*)                                                AS request_count,
    count(*) FILTER (WHERE a.outcome = 'answered')           AS answered_count,
    count(*) FILTER (WHERE a.outcome <> 'answered')          AS unanswered_count,
    round(avg(a.top_score)::numeric, 4)                      AS mean_top_score,
    round(avg(a.latency_ms)::numeric, 0)                     AS mean_latency_ms,
    count(f.id) FILTER (WHERE f.rating = 1)                  AS thumbs_up,
    count(f.id) FILTER (WHERE f.rating = -1)                 AS thumbs_down
FROM audit_log a
LEFT JOIN feedback f ON f.request_id = a.request_id
GROUP BY a.resolved_service_id;

-- Confusion points: what we could not answer. This is the "service
-- confusion / missing information" output the problem statement asks for.
CREATE OR REPLACE VIEW v_unanswered_queries AS
SELECT
    a.created_at,
    a.query_redacted,
    a.detected_language,
    a.input_mode,
    a.outcome,
    a.top_score,
    a.guardrail_flags
FROM audit_log a
WHERE a.outcome <> 'answered'
ORDER BY a.created_at DESC;

-- Language + modality mix, for the Indic-AI enablement evidence.
CREATE OR REPLACE VIEW v_language_mix AS
SELECT
    coalesce(detected_language, 'unknown') AS language,
    input_mode,
    count(*)                               AS request_count,
    count(*) FILTER (WHERE voice_output_used) AS spoke_answer_count,
    round(avg(stt_confidence)::numeric, 3) AS mean_stt_confidence
FROM audit_log
GROUP BY 1, 2;

-- Headline Responsible-AI metrics in one row.
CREATE OR REPLACE VIEW v_quality_metrics AS
SELECT
    count(*)                                                          AS total_requests,
    round(100.0 * count(*) FILTER (WHERE outcome = 'answered')
          / greatest(count(*),1), 1)                                  AS answer_rate_pct,
    round(100.0 * count(*) FILTER (WHERE jsonb_array_length(citations) > 0)
          / greatest(count(*) FILTER (WHERE outcome = 'answered'),1), 1) AS citation_rate_pct,
    round(100.0 * count(*) FILTER (WHERE NOT validation_passed)
          / greatest(count(*),1), 1)                                  AS validation_failure_pct,
    round(100.0 * count(*) FILTER (WHERE model_fallback_used)
          / greatest(count(*),1), 1)                                  AS fallback_rate_pct,
    round(100.0 * count(*) FILTER (WHERE array_length(pii_types_found,1) > 0)
          / greatest(count(*),1), 1)                                  AS pii_redaction_rate_pct,
    percentile_disc(0.5) WITHIN GROUP (ORDER BY latency_ms)            AS p50_latency_ms,
    percentile_disc(0.95) WITHIN GROUP (ORDER BY latency_ms)           AS p95_latency_ms
FROM audit_log;
