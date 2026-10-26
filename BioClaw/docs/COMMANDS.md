# 桌面业务命令索引

按模块组织命令名称与参数键，便于理解桌面宿主和网页之间的职责分工。当前作品集 HTTP API 见 [接口文档](API.md)。

## desktop-main

| 命令 | 参数键 |
| --- | --- |
| `chat_completion` | `messages`, `skills` |
| `converse_about_skill_result` | `skillId`, `action`, `current`, `resultContext`, `instruction` |
| `create_knowledge_library` | `request` |
| `delete_knowledge_document` | `documentId` |
| `delete_knowledge_library` | `libraryId` |
| `detect_python_interpreter` |  |
| `export_skill_artifacts` | `runId`, `artifactPaths`, `destination` |
| `general_chat_completion` | `messages`, `contexts` |
| `get_account_state` |  |
| `get_bootstrap_state` |  |
| `get_embedding_settings` |  |
| `get_knowledge_index_status` | `libraryId` |
| `get_llm_settings` |  |
| `get_python_interpreter_setting` |  |
| `get_skill_input_guide` | `skillId` |
| `get_skill_prompt_contexts` | `skillIds` |
| `import_external_skill` | `preparedPath` |
| `import_knowledge_documents` | `request` |
| `initialize_data_root` | `path` |
| `inspect_external_skill_source` | `source` |
| `inspect_skill_environment` | `skillId` |
| `install_skill` | `request` |
| `list_installed_skills` |  |
| `list_knowledge_documents` | `libraryId` |
| `list_knowledge_libraries` |  |
| `list_skill_catalog` | `query`, `category` |
| `load_workspace` |  |
| `plugin:dialog\|open` | `options` |
| `plugin:event\|emit` | `event`, `payload` |
| `plugin:event\|emit_to` | `target`, `event`, `payload` |
| `plugin:event\|listen` | `event`, `target`, `handler` |
| `plugin:event\|unlisten` | `event`, `eventId` |
| `plugin:resources\|close` | `rid` |
| `prepare_skill_environment` | `skillId` |
| `preview_attachment` | `path` |
| `rebuild_knowledge_index` | `libraryId` |
| `record_skill_installation` | `slug`, `eventType` |
| `revise_skill_parameters` | `skillId`, `action`, `current`, `instruction` |
| `run_skill` | `request` |
| `save_embedding_settings` |  |
| `save_llm_settings` | `provider`, `baseUrl`, `apiKey`, `model` |
| `save_python_interpreter` | `executable` |
| `save_workspace` | `snapshot` |
| `search_knowledge` | `libraryIds`, `query`, `limit` |
| `set_skill_enabled` | `skillId`, `enabled` |
| `sign_in_account` | `email`, `password` |
| `sign_out_account` |  |
| `test_embedding_settings` |  |
| `uninstall_skill` | `request` |

## desktop-remote

| 命令 | 参数键 |
| --- | --- |
| `close_remote_terminal` | `sessionId` |
| `delete_remote_profile` | `profileId` |
| `detect_openssh` |  |
| `inspect_local_transfer_sources` | `paths` |
| `list_remote_profiles` |  |
| `plugin:image\|from_bytes` | `bytes` |
| `plugin:image\|from_path` | `path` |
| `plugin:image\|new` | `rgba`, `width`, `height` |
| `plugin:image\|rgba` | `rid` |
| `plugin:image\|size` | `rid` |
| `plugin:webview\|clear_all_browsing_data` |  |
| `plugin:webview\|create_webview` | `windowLabel`, `options` |
| `plugin:webview\|get_all_webviews` |  |
| `plugin:webview\|reparent` | `label`, `window` |
| `plugin:webview\|set_webview_auto_resize` | `label`, `value` |
| `plugin:webview\|set_webview_background_color` | `color` |
| `plugin:webview\|set_webview_focus` | `label` |
| `plugin:webview\|set_webview_position` | `label`, `value` |
| `plugin:webview\|set_webview_size` | `label`, `value` |
| `plugin:webview\|set_webview_zoom` | `label`, `value` |
| `plugin:webview\|webview_close` | `label` |
| `plugin:webview\|webview_hide` | `label` |
| `plugin:webview\|webview_position` | `label` |
| `plugin:webview\|webview_show` | `label` |
| `plugin:webview\|webview_size` | `label` |
| `plugin:window\|activity_name` | `label` |
| `plugin:window\|center` | `label` |
| `plugin:window\|close` | `label` |
| `plugin:window\|create` | `options` |
| `plugin:window\|destroy` | `label` |
| `plugin:window\|get_all_windows` |  |
| `plugin:window\|hide` | `label` |
| `plugin:window\|inner_position` | `label` |
| `plugin:window\|inner_size` | `label` |
| `plugin:window\|is_always_on_top` | `label` |
| `plugin:window\|is_closable` | `label` |
| `plugin:window\|is_decorated` | `label` |
| `plugin:window\|is_enabled` | `label` |
| `plugin:window\|is_focused` | `label` |
| `plugin:window\|is_fullscreen` | `label` |
| `plugin:window\|is_maximizable` | `label` |
| `plugin:window\|is_maximized` | `label` |
| `plugin:window\|is_minimizable` | `label` |
| `plugin:window\|is_minimized` | `label` |
| `plugin:window\|is_resizable` | `label` |
| `plugin:window\|is_visible` | `label` |
| `plugin:window\|maximize` | `label` |
| `plugin:window\|minimize` | `label` |
| `plugin:window\|outer_position` | `label` |
| `plugin:window\|outer_size` | `label` |
| `plugin:window\|request_user_attention` | `label`, `value` |
| `plugin:window\|scale_factor` | `label` |
| `plugin:window\|scene_identifier` | `label` |
| `plugin:window\|set_always_on_bottom` | `label`, `value` |
| `plugin:window\|set_always_on_top` | `label`, `value` |
| `plugin:window\|set_background_color` | `color` |
| `plugin:window\|set_badge_count` | `label`, `value` |
| `plugin:window\|set_badge_label` | `label`, `value` |
| `plugin:window\|set_closable` | `label`, `value` |
| `plugin:window\|set_content_protected` | `label`, `value` |
| `plugin:window\|set_cursor_grab` | `label`, `value` |
| `plugin:window\|set_cursor_icon` | `label`, `value` |
| `plugin:window\|set_cursor_position` | `label`, `value` |
| `plugin:window\|set_cursor_visible` | `label`, `value` |
| `plugin:window\|set_decorations` | `label`, `value` |
| `plugin:window\|set_effects` | `label`, `value` |
| `plugin:window\|set_enabled` | `label`, `value` |
| `plugin:window\|set_focus` | `label` |
| `plugin:window\|set_focusable` | `label`, `value` |
| `plugin:window\|set_fullscreen` | `label`, `value` |
| `plugin:window\|set_icon` | `label`, `value` |
| `plugin:window\|set_ignore_cursor_events` | `label`, `value` |
| `plugin:window\|set_max_size` | `label`, `value` |
| `plugin:window\|set_maximizable` | `label`, `value` |
| `plugin:window\|set_min_size` | `label`, `value` |
| `plugin:window\|set_minimizable` | `label`, `value` |
| `plugin:window\|set_overlay_icon` | `label`, `value` |
| `plugin:window\|set_position` | `label`, `value` |
| `plugin:window\|set_progress_bar` | `label`, `value` |
| `plugin:window\|set_resizable` | `label`, `value` |
| `plugin:window\|set_shadow` | `label`, `value` |
| `plugin:window\|set_simple_fullscreen` | `label`, `value` |
| `plugin:window\|set_size` | `label`, `value` |
| `plugin:window\|set_size_constraints` | `label`, `value` |
| `plugin:window\|set_skip_taskbar` | `label`, `value` |
| `plugin:window\|set_theme` | `label`, `value` |
| `plugin:window\|set_title` | `label`, `value` |
| `plugin:window\|set_title_bar_style` | `label`, `value` |
| `plugin:window\|set_visible_on_all_workspaces` | `label`, `value` |
| `plugin:window\|show` | `label` |
| `plugin:window\|start_dragging` | `label` |
| `plugin:window\|start_resize_dragging` | `label`, `value` |
| `plugin:window\|theme` | `label` |
| `plugin:window\|title` | `label` |
| `plugin:window\|toggle_maximize` | `label` |
| `plugin:window\|unmaximize` | `label` |
| `plugin:window\|unminimize` | `label` |
| `resize_remote_terminal` | `sessionId`, `cols`, `rows` |
| `save_remote_profile` | `profile` |
| `start_remote_file_session` | `profileId`, `cols`, `rows` |
| `start_remote_terminal` | `profileId`, `cols`, `rows` |
| `write_remote_terminal` | `sessionId`, `data` |
