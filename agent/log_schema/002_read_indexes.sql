-- API exports must not scan a million newer runtime events.
CREATE INDEX log_events_bot_source_cursor ON log_events(bot_id, source, id DESC);
CREATE INDEX log_media_event ON log_media(event_id);
CREATE INDEX log_media_request ON log_media(request_id);
CREATE INDEX log_import_rejections ON log_import_records(import_id, source_position)
    WHERE error_message IS NOT NULL;
