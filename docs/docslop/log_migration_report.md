# SQL log migration report

Primary per-agent JSONL archives were streamed into per-agent SQL. Backup copies were excluded; original files remain untouched. Valid records rejected during normalization were retried. Rejected original bytes remain as base64 payloads linked from log_import_records.

| Agent | Imported records | Rejected originals preserved | Source MiB | Complete |
| --- | ---: | ---: | ---: | --- |
| ache | 30,608 | 66 | 48.0 | True |
| being | 2 | 0 | 0.0 | True |
| CASFY | 21,026 | 42 | 15.3 | True |
| default | 26 | 0 | 0.0 | True |
| DELPHI | 26,231 | 0 | 18.8 | True |
| delphi_ma | 663 | 0 | 0.2 | True |
| grossBOT | 16,341 | 0 | 10.9 | True |
| haml3t | 12,573 | 0 | 8.6 | True |
| koha | 29,135 | 0 | 33.5 | True |
| LOOP | 950,871 | 2,806 | 1338.0 | True |
| phrog | 63,662 | 831 | 77.2 | True |
| SHOGGOTH | 19,908 | 8 | 21.5 | True |
| tars_ma | 1,605 | 0 | 0.6 | True |

Total imported: 1,172,651; rejected originals preserved: 3,753.

## Rejection categories

- Expecting value: 2,013
- Extra data: 1,298
- Expecting ',' delimiter: 428
- Invalid control character at: 9
- 'utf-8' codec can't decode byte 0x80 in position 0: 2
- 'utf-8' codec can't decode byte 0x91 in position 0: 2
- 'utf-8' codec can't decode byte 0x99 in position 0: 1
