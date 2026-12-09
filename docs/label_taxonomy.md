# Label Taxonomy: 15 Original Classes vs. 9 Attack Families

## 1. Objective

CICIDS2017 exhibits severe class imbalance and fine-grained attack subtypes with very few samples. To evaluate both fine-grained detection and family-level generalization without hiding rare classes, this project investigates **both** label formulations side-by-side:

1. **15-Class Formulation:** Preserves all 15 original canonical CICIDS2017 labels.
2. **9-Family Formulation:** Aggregates closely related attack subtypes into 9 semantic families while keeping rare, distinct classes explicit.

## 2. Canonical Mapping Table

| # | Original Canonical Label (15-Class) | Broader Family (9-Family) | Rationale |
| :-: | :--- | :--- | :--- |
| 1 | `BENIGN` | `Benign` | Normal background traffic baseline |
| 2 | `DoS Hulk` | `DoS` | Single-source HTTP flood |
| 3 | `DoS GoldenEye` | `DoS` | Single-source HTTP keep-alive exhaustion |
| 4 | `DoS slowloris` | `DoS` | Slow HTTP header exhaustion |
| 5 | `DoS Slowhttptest` | `DoS` | Slow HTTP body/read exhaustion |
| 6 | `DDoS` | `DDoS` | Distributed denial-of-service (distinct traffic topology from single-host DoS) |
| 7 | `PortScan` | `PortScan` | Network reconnaissance / port probing |
| 8 | `FTP-Patator` | `Brute Force` | Credential brute-forcing over FTP |
| 9 | `SSH-Patator` | `Brute Force` | Credential brute-forcing over SSH |
| 10 | `Bot` | `Bot` | Botnet command-and-control / Ares traffic |
| 11 | `Web Attack - Brute Force` | `Web Attack` | Web application login brute-force |
| 12 | `Web Attack - XSS` | `Web Attack` | Cross-site scripting attempts |
| 13 | `Web Attack - Sql Injection` | `Web Attack` | SQL injection attempts |
| 14 | `Infiltration` | `Infiltration` | Post-exploitation / internal network pivot |
| 15 | `Heartbleed` | `Heartbleed` | TLS OpenSSL memory-disclosure exploit |

## 3. Rare-Class & Raw-Label Policies

- **No silent deletion of rare classes:** Ultra-rare classes (`Heartbleed`, `Infiltration`, `Web Attack - Sql Injection`) must be inspected, quantified, and explicitly reported in both 15-class and 9-family analyses.
- **Verified raw Web Attack aliases (exact byte evidence):** Byte-level inspection of `data/raw/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` and `reports/tables/data_audit_report.pre_alias.json` established that all `2,180` unmapped rows contain the literal UTF-8 byte sequence `0xEF 0xBF 0xBD` (`U+FFFD`) between `Web Attack ` and the subtype:
  - `b'Web Attack \xef\xbf\xbd Brute Force'` (`1,507` rows) → `Web Attack - Brute Force` (`Web Attack` family)
  - `b'Web Attack \xef\xbf\xbd Sql Injection'` (`21` rows) → `Web Attack - Sql Injection` (`Web Attack` family)
  - `b'Web Attack \xef\xbf\xbd XSS'` (`652` rows) → `Web Attack - XSS` (`Web Attack` family)
  Only these three exact string entries are registered in `observed_raw_aliases` inside `configs/label_mapping.yaml`; broad Unicode replacement or substring matching is prohibited, and `raw_label` is preserved verbatim in cleaned metadata.
- **Zero unmapped drops:** Any raw label not matched by canonical names or verified `observed_raw_aliases` must raise/report an explicit audit failure rather than being silently dropped or coerced.
