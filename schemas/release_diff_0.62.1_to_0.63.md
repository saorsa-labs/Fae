# x0x Release Diff: `0.62.1` -> `0.63`

## Surface Counts

| Surface | Previous | New | Delta |
|---|---:|---:|---:|
| `rest_endpoints` | 249 | 252 | +3 |
| `extra_mounted_routes` | 6 | 6 | 0 |
| `cli_subcommands` | 23 | 287 | +264 |
| `daemonless_cli_commands` | 23 | 23 | 0 |
| `mcp_tools` | 6 | 6 | 0 |
| `websocket_endpoints` | 3 | 3 | 0 |
| `config_sections` | 19 | 19 | 0 |
| `plan_areas` | 0 | 22 | +22 |

## Added REST Endpoints

- `DELETE /direct/requests/:id` (`DMs`, CLI: `direct requests drop`): Drop a pending direct-message request without delivering it
- `GET /direct/requests` (`DMs`, CLI: `direct requests list`): List pending direct-message requests from verified non-trusted senders
- `POST /direct/requests/:id/accept` (`DMs`, CLI: `direct requests accept`): Accept a pending direct-message request and replay it into DM history and events

## Modified REST Endpoints

- `GET /groups/discover`: +params=['after', 'limit', 'q', 'tag'], -params=[], +extensions=[]
- `POST /direct/send`: +params=['to_rider'], -params=[], +extensions=['owner_rider_dm']

## Removed REST Endpoints

- None

## Config Keys Added

- `[connect_acl]`: `allow_entry`
- `[exec_acl]`: `allow_entry`, `warn_duration_secs`, `warn_stderr_bytes`, `warn_stdout_bytes`
- `[gossip]`: `participation`, `participation_reason`
- `[network]`: `force_advertise_public`, `site_max_upload_mbps`, `site_observed_ip`
- `[notify]`: `allow_insecure_loopback_for_test`

## Release Highlights (#2469 / #2516 / Direct Requests)

- **#2469 Owner-to-Rider DM**: `application/x0x-owner-rider-dm+json` v1 (`x0x direct send --to-rider <rider> <daemon> <msg>`, native_in_repo=False)
- **#2516 Rider APIs (12)**: `POST /owner/riders`, `GET /owner/riders`, `DELETE /owner/riders/:id`, `DELETE /owner/riders/:id/vetoes`, `GET /rider/directory`, `GET /rider/inbox`, `POST /rider/inbox/ack`, `GET /rider/events`, `POST /rider/status`, `POST /rider/refresh`, `POST /rider/veto`, `POST /rider/dm/send`
- **Direct DM Requests (3)**: `GET /direct/requests`, `POST /direct/requests/:id/accept`, `DELETE /direct/requests/:id`

## PLAN-v3 22 Area Coverage Counts

- `identity`: 92
- `contacts/trust`: 17
- `names`: 16
- `DMs`: 22
- `groups/named groups`: 121
- `presence`: 12
- `KV`: 20
- `task lists`: 12
- `files`: 11
- `calls/GUI`: 18
- `riders`: 23
- `ACP/harnesses`: 19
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
