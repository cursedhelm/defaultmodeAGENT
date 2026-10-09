-- Stable log schema. Domain stores (memory, spike actions, todos, bookshelf)
-- remain authoritative for their own state; these tables record observations.
CREATE TABLE log_payloads (
    payload_id INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL CHECK(length(sha256) = 64),
    media_type TEXT NOT NULL DEFAULT 'text/plain',
    encoding TEXT NOT NULL DEFAULT 'utf-8',
    byte_count INTEGER NOT NULL CHECK(byte_count >= 0),
    content TEXT NOT NULL,
    UNIQUE(sha256, media_type, encoding)
);
CREATE TABLE log_sessions (
    session_id TEXT PRIMARY KEY,
    bot_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    started_at_utc TEXT NOT NULL,
    ended_at_utc TEXT,
    code_version TEXT,
    config_payload_id INTEGER REFERENCES log_payloads(payload_id)
);
CREATE TABLE log_turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES log_sessions(session_id),
    bot_id TEXT NOT NULL,
    parent_turn_id TEXT REFERENCES log_turns(turn_id) DEFERRABLE INITIALLY DEFERRED,
    flow TEXT NOT NULL, -- chat, file_analysis, reflection, dmn, spike, command
    platform TEXT,
    conversation_id TEXT,
    channel_id TEXT,
    channel_name TEXT,
    user_id TEXT,
    user_name TEXT,
    source_message_id TEXT,
    started_at_utc TEXT NOT NULL,
    ended_at_utc TEXT,
    status TEXT NOT NULL DEFAULT 'started'
);
CREATE TABLE log_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    bot_id TEXT NOT NULL,
    session_id TEXT REFERENCES log_sessions(session_id),
    turn_id TEXT REFERENCES log_turns(turn_id),
    parent_event_id TEXT REFERENCES log_events(event_id) DEFERRABLE INITIALLY DEFERRED,
    request_id TEXT, -- Correlation may precede API-call insertion.
    occurred_at_utc TEXT NOT NULL,
    recorded_at_utc TEXT NOT NULL,
    source_timestamp TEXT, -- Preserve original ambiguous/local legacy timestamps.
    source TEXT NOT NULL, -- runtime, api, stdlib, imported
    component TEXT NOT NULL,
    event_type TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'INFO',
    user_id TEXT,
    user_name TEXT,
    channel_id TEXT,
    channel_name TEXT,
    message TEXT,
    error_type TEXT,
    error_message TEXT,
    stack_payload_id INTEGER REFERENCES log_payloads(payload_id),
    attributes_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(attributes_json))
);
CREATE TABLE log_event_payloads (
    event_id TEXT NOT NULL REFERENCES log_events(event_id),
    field_name TEXT NOT NULL,
    representation TEXT NOT NULL, -- full_source, model_input, output, preview, structured
    payload_id INTEGER NOT NULL REFERENCES log_payloads(payload_id),
    PRIMARY KEY(event_id, field_name)
);
CREATE TABLE log_api_calls (
    request_id TEXT PRIMARY KEY,
    event_id TEXT UNIQUE REFERENCES log_events(event_id),
    bot_id TEXT NOT NULL,
    session_id TEXT REFERENCES log_sessions(session_id),
    turn_id TEXT REFERENCES log_turns(turn_id),
    conversation_id TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'started',
    started_at_utc TEXT,
    ended_at_utc TEXT,
    duration_ms REAL CHECK(duration_ms >= 0),
    temperature REAL,
    top_p REAL,
    frequency_penalty REAL,
    presence_penalty REAL,
    sampling_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(sampling_json)),
    estimated_input_tokens INTEGER CHECK(estimated_input_tokens >= 0),
    estimated_output_tokens INTEGER CHECK(estimated_output_tokens >= 0),
    provider_input_tokens INTEGER CHECK(provider_input_tokens >= 0),
    provider_output_tokens INTEGER CHECK(provider_output_tokens >= 0),
    provider_total_tokens INTEGER CHECK(provider_total_tokens >= 0),
    provider_reasoning_tokens INTEGER CHECK(provider_reasoning_tokens >= 0),
    provider_cached_tokens INTEGER CHECK(provider_cached_tokens >= 0),
    finish_reason TEXT,
    error_type TEXT,
    error_message TEXT,
    output_payload_id INTEGER REFERENCES log_payloads(payload_id),
    reasoning_payload_id INTEGER REFERENCES log_payloads(payload_id),
    provider_metadata_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(provider_metadata_json))
);
CREATE TABLE log_api_messages (
    request_id TEXT NOT NULL REFERENCES log_api_calls(request_id),
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    role TEXT NOT NULL,
    field_name TEXT NOT NULL, -- system_prompt, supplemental_system_context, user_content
    representation TEXT NOT NULL,
    payload_id INTEGER NOT NULL REFERENCES log_payloads(payload_id),
    PRIMARY KEY(request_id, sequence)
);
CREATE TABLE log_api_attempts (
    attempt_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL REFERENCES log_api_calls(request_id),
    round_index INTEGER NOT NULL CHECK(round_index >= 0),
    retry_index INTEGER NOT NULL CHECK(retry_index >= 0),
    started_at_utc TEXT NOT NULL,
    ended_at_utc TEXT,
    status TEXT NOT NULL,
    provider_request_id TEXT,
    error_type TEXT,
    error_message TEXT,
    request_payload_id INTEGER REFERENCES log_payloads(payload_id),
    response_payload_id INTEGER REFERENCES log_payloads(payload_id),
    UNIQUE(request_id, round_index, retry_index)
);
CREATE TABLE log_tool_calls (
    tool_execution_id TEXT PRIMARY KEY,
    request_id TEXT REFERENCES log_api_calls(request_id),
    attempt_id TEXT REFERENCES log_api_attempts(attempt_id),
    event_id TEXT REFERENCES log_events(event_id),
    provider_call_id TEXT,
    tool_call_id TEXT,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at_utc TEXT,
    ended_at_utc TEXT,
    arguments_payload_id INTEGER REFERENCES log_payloads(payload_id),
    result_payload_id INTEGER REFERENCES log_payloads(payload_id),
    is_error INTEGER NOT NULL DEFAULT 0 CHECK(is_error IN (0, 1))
);
CREATE TABLE log_interactions (
    event_id TEXT PRIMARY KEY REFERENCES log_events(event_id),
    turn_id TEXT REFERENCES log_turns(turn_id),
    request_id TEXT REFERENCES log_api_calls(request_id),
    user_message_payload_id INTEGER REFERENCES log_payloads(payload_id),
    delivered_response_payload_id INTEGER REFERENCES log_payloads(payload_id),
    reply_payload_id INTEGER REFERENCES log_payloads(payload_id),
    files_payload_id INTEGER REFERENCES log_payloads(payload_id),
    delivery_status TEXT,
    memory_save_status TEXT
);
CREATE TABLE log_cognition (
    event_id TEXT PRIMARY KEY REFERENCES log_events(event_id),
    kind TEXT NOT NULL,
    generation_method TEXT, -- api, chronpression, unknown; don't invent an API call for local DMN
    seed_memory_id TEXT,
    seed_payload_id INTEGER REFERENCES log_payloads(payload_id),
    thought_payload_id INTEGER REFERENCES log_payloads(payload_id),
    amygdala_response REAL,
    temperature REAL,
    tension TEXT,
    target_channel_id TEXT,
    location TEXT,
    target_score REAL,
    threshold REAL,
    surfaces_evaluated INTEGER,
    viable_count INTEGER,
    memory_count INTEGER,
    conversation_messages INTEGER,
    related_memories_count INTEGER,
    similar_memories_count INTEGER,
    combination_threshold REAL,
    action_event_id TEXT, -- External spike repository ID, distinct from log event_id.
    action TEXT,
    action_status TEXT,
    prior_attempts INTEGER,
    grounded INTEGER CHECK(grounded IN (0, 1)),
    release_recommended INTEGER CHECK(release_recommended IN (0, 1))
);
CREATE TABLE log_memory_operations (
    event_id TEXT PRIMARY KEY REFERENCES log_events(event_id),
    operation TEXT NOT NULL,
    memory_id TEXT,
    index_generation TEXT, -- Index IDs can change during compaction.
    source_memory_hash TEXT,
    user_id TEXT,
    affected_count INTEGER CHECK(affected_count >= 0),
    memory_payload_id INTEGER REFERENCES log_payloads(payload_id),
    changes_payload_id INTEGER REFERENCES log_payloads(payload_id)
);
CREATE TABLE log_media (
    media_id INTEGER PRIMARY KEY,
    event_id TEXT REFERENCES log_events(event_id),
    request_id TEXT REFERENCES log_api_calls(request_id),
    kind TEXT NOT NULL,
    filename TEXT,
    mime_type TEXT,
    source_uri TEXT,
    sha256 TEXT,
    byte_count INTEGER CHECK(byte_count >= 0),
    width INTEGER,
    height INTEGER,
    duration_seconds REAL,
    capture_status TEXT NOT NULL, -- metadata_only, stored, ephemeral, unavailable
    metadata_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(metadata_json))
);
CREATE TABLE log_compression (
    compression_id INTEGER PRIMARY KEY,
    event_id TEXT REFERENCES log_events(event_id),
    request_id TEXT REFERENCES log_api_calls(request_id),
    turn_id TEXT REFERENCES log_turns(turn_id),
    source_message_id TEXT,
    pass TEXT NOT NULL, -- budget, age, document, surface_context
    policy_version TEXT NOT NULL,
    message_age INTEGER,
    requested_strength REAL CHECK(requested_strength BETWEEN 0 AND 1),
    fuzzy_strength REAL,
    horizon INTEGER,
    token_budget INTEGER,
    input_tokens INTEGER NOT NULL CHECK(input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK(output_tokens >= 0),
    duration_ms REAL CHECK(duration_ms >= 0),
    fallback_reason TEXT,
    source_payload_id INTEGER REFERENCES log_payloads(payload_id),
    result_payload_id INTEGER REFERENCES log_payloads(payload_id)
);
CREATE TABLE log_import_sources (
    import_id INTEGER PRIMARY KEY,
    bot_id TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    source_bytes INTEGER NOT NULL,
    last_position INTEGER NOT NULL DEFAULT 0,
    imported_records INTEGER NOT NULL DEFAULT 0,
    rejected_records INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    UNIQUE(source_path, source_sha256)
);
CREATE TABLE log_import_records (
    import_id INTEGER NOT NULL REFERENCES log_import_sources(import_id),
    source_position INTEGER NOT NULL,
    event_id TEXT REFERENCES log_events(event_id),
    error_message TEXT,
    raw_payload_id INTEGER REFERENCES log_payloads(payload_id),
    PRIMARY KEY(import_id, source_position)
);
CREATE INDEX log_events_bot_cursor ON log_events(bot_id, id DESC);
CREATE INDEX log_events_bot_time ON log_events(bot_id, occurred_at_utc DESC, id DESC);
CREATE INDEX log_events_type_time ON log_events(bot_id, event_type, occurred_at_utc DESC);
CREATE INDEX log_events_user_time ON log_events(bot_id, user_id, occurred_at_utc DESC);
CREATE INDEX log_events_channel_time ON log_events(bot_id, channel_id, occurred_at_utc DESC);
CREATE INDEX log_events_turn ON log_events(turn_id, id);
CREATE INDEX log_events_request ON log_events(request_id, id);
CREATE INDEX log_events_level ON log_events(bot_id, level, id DESC);
CREATE INDEX log_api_calls_turn ON log_api_calls(turn_id);
CREATE INDEX log_api_calls_model_time ON log_api_calls(bot_id, provider, model, ended_at_utc DESC);
CREATE INDEX log_turns_conversation ON log_turns(bot_id, conversation_id, started_at_utc DESC);
CREATE INDEX log_compression_request ON log_compression(request_id);
