# x0x Release Diff: `0.62.1` -> `0.63.0`

## Surface Counts

| Surface | Previous | New | Delta |
|---|---:|---:|---:|
| `rest_endpoints` | 249 | 249 | 0 |
| `extra_mounted_routes` | 2 | 6 | +4 |
| `cli_subcommands` | 270 | 275 | +5 |
| `daemonless_cli_commands` | 11 | 15 | +4 |
| `mcp_tools` | 6 | 6 | 0 |
| `websocket_endpoints` | 3 | 3 | 0 |
| `config_sections` | 19 | 19 | 0 |
| `plan_areas` | 22 | 22 | 0 |

## Added REST Endpoints

- None

## Modified REST Endpoints

- `GET /rider/events`: +params=['after_id'], -params=[], +extensions=[]
- `GET /rider/inbox`: +params=['after_id', 'include_acked', 'limit', 'scope'], -params=[], +extensions=[]
- `PATCH /task-lists/:id/tasks/:tid`: +params=['to_agent'], -params=[], +extensions=[]
- `POST /groups/:id/secure/send`: +params=['body', 'mentions'], -params=[], +extensions=[]
- `POST /owner/harnesses`: +params=['allow_foreign_wake', 'auto_wake', 'bin', 'bin_path', 'cwd', 'foreign_wake_profile', 'group_id', 'label', 'max_wakes_per_day', 'max_wakes_per_hour', 'sub_agent_id', 'wake_delay_secs'], -params=[], +extensions=[]
- `POST /rider/dm/send`: +params=['body', 'daemon_agent_id', 'target_sub_agent_id'], -params=[], +extensions=[]
- `POST /rider/inbox/ack`: +params=['msg_ids', 'up_to_id'], -params=[], +extensions=[]
- `POST /rider/refresh`: +params=['delegation', 'groups', 'scopes', 'ttl_secs'], -params=[], +extensions=[]
- `POST /rider/status`: +params=['state'], -params=[], +extensions=[]
- `POST /rider/veto`: +params=['family_id', 'reason', 'target_sub_agent_id'], -params=[], +extensions=[]

## Removed REST Endpoints

- None

## Config Keys Added

- None

## Release Highlights

- **#2516 Rider APIs (12)**: `POST /owner/riders`, `GET /owner/riders`, `DELETE /owner/riders/:id`, `DELETE /owner/riders/:id/vetoes`, `GET /rider/directory`, `GET /rider/inbox`, `POST /rider/inbox/ack`, `GET /rider/events`, `POST /rider/status`, `POST /rider/refresh`, `POST /rider/veto`, `POST /rider/dm/send`

## PLAN-v3 22 Area Coverage Counts

- `identity`: 92
- `contacts/trust`: 17
- `names`: 16
- `DMs`: 15
- `groups/named groups`: 121
- `presence`: 12
- `KV`: 20
- `task lists`: 12
- `files`: 11
- `calls/GUI`: 18
- `riders`: 23
- `ACP/harnesses`: 12
- `ShareGrants`: 18
- `machines/exec`: 33
- `network/discovery`: 60
- `config/ACL`: 33
- `upgrade`: 7
- `history`: 17
- `websocket`: 9
- `AI gateway`: 8
- `MCP tools`: 7
- `multi-step`: 2
