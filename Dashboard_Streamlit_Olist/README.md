# Dashboard Pantauan Pengiriman Olist

Ekstrak ZIP dan jalankan dari folder dashboard dengan Python 3.10 atau lebih baru.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Unggah CSV siap model melalui sidebar. Untuk memuat otomatis, letakkan `olist_orders_prepared(1).csv` di folder yang sama dengan `app.py`. CSV proyek diperoleh dari notebook yang sudah ada.

**Ringkasan** menampilkan KPI dan grafik yang mengikuti filter. **Laboratorium kuota** memakai seluruh split pilihan. **Daftar pantauan** menerapkan pencarian setelah pemeringkatan harian. Definisi dan batas penggunaan tersedia di **Metodologi**.

Pada CSV proyek dan kuota 10%, data uji seharusnya menghasilkan 1.844 pantauan untuk masing-masing strategi, dengan 126 keterlambatan terjaring menggunakan Regresi Logistik C dan 165 menggunakan aturan bisnis. Pada validasi, hasilnya 421 dan 68 dari masing-masing 1.824 pantauan.
