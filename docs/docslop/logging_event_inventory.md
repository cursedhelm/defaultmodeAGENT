# Current structured log fields

Generated from source AST, not runtime/private log data. Dynamic level messages and lifecycle gaps are described in logging_sql.md. Regenerate with utils/audit_logging.py --output docs/logging_event_inventory.md.

| Source | Event | Fields |
| --- | --- | --- |
| agent/agent_core.py:369 | chat_interaction | ai_response, channel, event, reply_to, system_prompt, temperature, timestamp, user_content, user_id, user_message, user_name |
| agent/agent_core.py:388 | chat_error | channel, error, event, timestamp, user_id, user_name |
| agent/agent_core.py:427 | media_received | channel_id, event, media, user_id, user_name |
| agent/agent_core.py:880 | file_analysis | ai_response, event, files_processed, media, timestamp, user_id, user_message, user_name |
| agent/agent_core.py:970 | thought_generation | event, memory_text, thought_response, timestamp, user_id, user_name |
| agent/api_client.py:1214 | API/variable | api_type, duration_ms, error, error_type, model, started_at, status, supplemental_system_context, system_prompt, timestamp, user_content |
| agent/api_client.py:1241 | API/variable | ai_output, api_type, conversation_id, duration_ms, input_tokens, is_audio, is_image, media, model, num_audio, num_images, output_tokens, provider_response, sampling, started_at, supplemental_system_context, system_prompt, timestamp, total_tokens, user_content |
| agent/defaultmode.py:302 | dmn_process_start | event, related_memories_count, seed_memory, timestamp, user_id, user_name |
| agent/defaultmode.py:344 | dmn_memory_processing | combination_threshold, event, memory_context, similar_memories_count, timestamp, user_id |
| agent/defaultmode.py:583 | dmn_neighbour_thinning | event, thinned, timestamp |
| agent/defaultmode.py:588 | dmn_thought_generated | amygdala_response, event, generated_thought, seed_memory, system_prompt, temperature, timestamp, user_content, user_id, user_name |
| agent/defaultmode.py:605 | dmn_thought_error | error, event, timestamp, user_id, user_name |
| agent/defaultmode.py:629 | dmn_memory_cleanup | disconnected_memories, event, owners, removed, timestamp |
| agent/discord_bot.py:372 | thought_generation | event, memory_text, thought_response, timestamp, user_id, user_name |
| agent/discord_bot.py:743 | bot_ready | bot_id, bot_name, event, timestamp |
| agent/discord_bot.py:937 | add_memory | event, memory_text, timestamp, user_id, user_name |
| agent/discord_bot.py:952 | clear_user_memories | event, timestamp, user_id, user_name |
| agent/logger.py:80 | API/variable | event, level, message |
| agent/spike.py:398 | spike_no_target | event, final_n, orphaned_memory, scores, surfaces_evaluated, threshold |
| agent/spike.py:416 | spike_target_found | event, orphaned_memory, scores, surfaces_evaluated, target_channel, target_score, viable_count |
| agent/spike.py:570 | spike_energy_exhausted | event, event_id, prior_attempts, source_memory_hash |
| agent/spike.py:949 | spike_action_completed | action, event, event_id, executions, grounded, release_recommended, status |
| agent/spike.py:1126 | spike_api_call | channel_id, conversation_context, conversation_msgs, event, formatted_orphan, location, memory_context, memory_count, orphaned_memory, score, system_prompt, temperature, tension, themes, timestamp, user_content |
| agent/spike.py:1170 | spike_silence | channel_id, event, location, raw_response, score, timestamp |
| agent/spike.py:1204 | spike_fired | channel_id, event, location, memory_context_size, orphaned_memory, response, score, timestamp |
| agent/spike.py:1273 | spike_reflect_call | event, location, memory_text, system_prompt, timestamp, user_content |
| agent/spike.py:1301 | spike_reflection_saved | event, location, reflection, timestamp |
