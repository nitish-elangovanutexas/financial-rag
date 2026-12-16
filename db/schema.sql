CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id      TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL,
    source_type   TEXT NOT NULL,            -- 'cfpb_complaint' | '10-K'
    entity        TEXT NOT NULL,            -- ticker: JPM | BAC | WFC
    filing_date   DATE,
    section_title TEXT,
    chunk_index   INTEGER NOT NULL,
    content       TEXT NOT NULL,
    metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,   -- includes chunk_mode: structure | fixed | all
    embedding     VECTOR(768) NOT NULL
);

CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS document_chunks_entity_idx      ON document_chunks (entity);
CREATE INDEX IF NOT EXISTS document_chunks_source_type_idx ON document_chunks (source_type);
CREATE INDEX IF NOT EXISTS document_chunks_doc_id_idx      ON document_chunks (doc_id);
