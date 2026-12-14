# x0x Release Diff: `0.63.0` -> `0.64.0`

## Surface Counts

| Surface | Previous | New | Delta |
|---|---:|---:|---:|
| `rest_endpoints` | 249 | 253 | +4 |
| `extra_mounted_routes` | 6 | 6 | 0 |
| `cli_subcommands` | 275 | 280 | +5 |
| `daemonless_cli_commands` | 15 | 15 | 0 |
| `mcp_tools` | 6 | 6 | 0 |
| `websocket_endpoints` | 3 | 3 | 0 |
| `config_sections` | 19 | 19 | 0 |
| `plan_areas` | 22 | 22 | 0 |

## Added REST Endpoints

- `DELETE /direct/requests/:id` (`DMs`, CLI: `direct requests drop`): Drop a pending direct-message request without delivering it
- `GET /direct/requests` (`DMs`, CLI: `direct requests list`): List pending direct-message requests from verified non-trusted senders
- `POST /contacts/prune` (`contacts/trust`, CLI: `contacts prune`): List or remove Unknown contacts that hold nothing the owner or a direct message put there
- `POST /direct/requests/:id/accept` (`DMs`, CLI: `direct requests accept`): Accept a pending direct-message request and replay it into DM history and events

## Modified REST Endpoints

- `GET /direct/events`: +params=['include_protocol'], -params=[], +extensions=[]
- `GET /groups/discover`: +params=['after', 'limit', 'q', 'tag'], -params=[], +extensions=[]
- `GET /ws/direct`: +params=['include_protocol'], -params=[], +extensions=[]
- `POST /direct/send`: +params=['ack_timeout_ms', 'queue_on_ack_timeout_ms'], -params=[], +extensions=[]

## Removed REST Endpoints

- None

## Config Keys Added

- `[network]`: `force_advertise_public`, `site_max_upload_mbps`, `site_observed_ip`

## Release Highlights

- **#2516 Rider APIs (12)**: `POST /owner/riders`, `GET /owner/riders`, `DELETE /owner/riders/:id`, `DELETE /owner/riders/:id/vetoes`, `GET /rider/directory`, `GET /rider/inbox`, `POST /rider/inbox/ack`, `GET /rider/events`, `POST /rider/status`, `POST /rider/refresh`, `POST /rider/veto`, `POST /rider/dm/send`
- **Direct DM Requests (3)**: `GET /direct/requests`, `POST /direct/requests/:id/accept`, `DELETE /direct/requests/:id`

## PLAN-v3 22 Area Coverage Counts

- `identity`: 103
- `contacts/trust`: 19
- `names`: 16
- `DMs`: 21
- `groups/named groups`: 111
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
