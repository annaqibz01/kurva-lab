# kurva-lab

Laboratorium riset algoritma dan arsitektur berbasis Rust untuk proyek **kurva** (termasuk eksperimen & porting dari repo `vector-machine-re`).

Dirancang untuk **iterasi cepat**, bukan untuk production — konfigurasi sengaja dibuat ringan dan minim boilerplate.

## Perintah Cepat

```bash
cargo check     # Cek compile paling cepat
cargo test      # Jalankan unit test
cargo run       # Jalankan binary eksperimen
```

## Struktur

- `src/lib.rs` — modul inti / prototipe algoritma
- `src/main.rs` — entry point eksperimen cepat
- `.agents/` — konfigurasi environment & panduan agent untuk repo ini
