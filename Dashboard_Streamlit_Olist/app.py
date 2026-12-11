from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import roc_auc_score

from engine import APPROACHES, evaluate, load_csv, rank, score

st.set_page_config(page_title='Olist | Pantauan Pengiriman', layout='wide')
st.markdown('**PORTOFOLIO DATA SCIENTIST**')
st.title('Pantauan keterlambatan Olist')
st.write('Eksplorasi pesanan historis dan bandingkan strategi pemantauan pada kapasitas harian yang sama.')

with st.sidebar:
    st.header('Sumber data')
    uploaded = st.file_uploader('CSV siap model Olist', type='csv')
    root = Path(__file__).resolve().parent
    local = next(iter(sorted(root.glob('olist_orders_prepared*.csv'))), None)
    if uploaded is None and local is None:
        st.info('Unggah CSV siap model untuk memulai.')
        st.stop()
    content = uploaded.getvalue() if uploaded is not None else local.read_bytes()
    st.caption(uploaded.name if uploaded is not None else local.name)

try:
    frame = st.cache_data(load_csv, show_spinner=False)(content)
except (ValueError, UnicodeError) as exc:
    st.error(str(exc))
    st.stop()

overview, lab, queue, methods = st.tabs(['Ringkasan', 'Laboratorium kuota', 'Daftar pantauan', 'Metodologi'])
palette = ['#0E606E', '#D78536', '#69A5AD']


def pct(value):
    return '—' if pd.isna(value) else f'{value:.2%}'.replace('.', ',')


def count(value):
    return f'{value:,}'.replace(',', '.')


def download(label, data, name):
    st.download_button(label, data.to_csv(index=False).encode('utf-8-sig'), name, 'text/csv')


with overview:
    st.header('Ringkasan pesanan')
    filters = st.columns(4)
    start, end = frame.hari.min().date(), frame.hari.max().date()
    dates = filters[0].date_input('Tanggal pembelian', (start, end), min_value=start, max_value=end)
    states = filters[1].multiselect('Negara bagian', sorted(frame.customer_state.unique()))
    splits = filters[2].multiselect('Split', ['train', 'validation', 'test'])
    routes = filters[3].multiselect('Rute', sorted(frame.has_interstate_seller.unique()))
    st.caption('Filter kosong mencakup semua nilai. Filter ini berlaku pada Ringkasan.')
    view = frame
    if len(dates) == 2:
        view = view[view.hari.dt.date.between(*dates)]
    for col, values in [('customer_state', states), ('split', splits), ('has_interstate_seller', routes)]:
        if values:
            view = view[view[col].isin(values)]
    if view.empty:
        st.info('Tidak ada pesanan untuk kombinasi filter ini.')
    else:
        late = int(view.late_flag.sum())
        for col, label, value in zip(st.columns(4), ['Pesanan', 'Terlambat', 'Tepat waktu', 'Tingkat terlambat'],
                                     [count(len(view)), count(late), count(len(view)-late), pct(late/len(view))]):
            col.metric(label, value)
        left, right = st.columns(2)
        monthly = view.groupby('bulan').late_flag.agg(pesanan='size', terlambat='sum', proporsi='mean').reset_index()
        trend = px.line(monthly, x='bulan', y='proporsi', markers=True, hover_data=['pesanan','terlambat'],
                        title='Proporsi terlambat menurut bulan beli', color_discrete_sequence=palette)
        trend.update_yaxes(tickformat='.0%', title='Pesanan terlambat')
        trend.update_xaxes(title='Bulan')
        left.plotly_chart(trend)
        minimum = right.number_input('Minimum pesanan per wilayah', 1, value=100)
        regional = view.groupby('customer_state').late_flag.agg(pesanan='size', terlambat='sum', proporsi='mean').reset_index()
        regional = regional[regional.pesanan.ge(minimum)].nlargest(10, 'proporsi').sort_values('proporsi')
        if regional.empty:
            right.info('Belum ada wilayah dengan volume minimum tersebut.')
        else:
            bars = px.bar(regional, x='proporsi', y='customer_state', orientation='h', hover_data=['pesanan','terlambat'],
                          title='Wilayah dengan proporsi terlambat tertinggi', color_discrete_sequence=palette)
            bars.update_xaxes(tickformat='.0%', title='Pesanan terlambat')
            bars.update_yaxes(title='Negara bagian')
            right.plotly_chart(bars)
        download('Unduh pesanan hasil filter', view.drop(columns=['bulan','hari']), 'pesanan_olist.csv')

with lab:
    st.header('Simulasi kapasitas pemantauan')
    split = st.radio('Periode evaluasi', ['test', 'validation'], horizontal=True,
                     format_func={'test':'Uji','validation':'Validasi'}.get)
    quota = st.slider('Kuota pantauan per hari (%)', 1, 50, 10)
    st.caption('Jumlah pantauan dihitung setiap hari dan dibulatkan ke bawah. Evaluasi menggunakan seluruh periode terpilih.')
    try:
        scored = st.cache_data(score, show_spinner='Menghitung skor dari data latih…')(frame)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    cohort = scored[scored.split.eq(split)]
    ranked = {name: rank(cohort, column) for name, column in APPROACHES.items()}
    chosen = {}
    rows = []
    curve = []
    for name, data in ranked.items():
        result, chosen[name] = evaluate(data, quota)
        auc = roc_auc_score(data.late_flag, data[APPROACHES[name]]) if data.late_flag.nunique() == 2 else None
        rows.append({'Pendekatan': name, 'Dipantau': result['monitored'], 'Terlambat terjaring': result['tp'],
                     'Recall': pct(result['recall']), 'Precision': pct(result['precision']),
                     'F1': pct(result['f1']), 'Akurasi': pct(result['accuracy']),
                     'ROC-AUC': '—' if auc is None else f'{auc:.3f}'.replace('.', ',')})
        for k in sorted(set([1, 5, 10, 15, 20, 30, 40, 50, quota])):
            stats, _ = evaluate(data, k)
            curve.extend({'Kuota': k, 'Pendekatan': name, 'Metrik': label, 'Nilai': stats[key]}
                         for label, key in [('Recall','recall'), ('Precision','precision')])
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    lcol, rcol = st.columns(2)
    selection = lcol.selectbox('Pendekatan untuk matriks konfusi', list(APPROACHES))
    result, _ = evaluate(ranked[selection], quota)
    matrix = pd.DataFrame([[result['tn'], result['fp']], [result['fn'], result['tp']]],
                          index=['Aktual tepat waktu', 'Aktual terlambat'], columns=['Di luar pantauan', 'Dipantau'])
    lcol.dataframe(matrix)
    lcol.caption('Prediksi positif berarti pesanan masuk daftar pantauan.')
    metric = rcol.radio('Metrik pada kurva', ['Recall','Precision'], horizontal=True)
    curve_frame = pd.DataFrame(curve)
    fig = px.line(curve_frame[curve_frame.Metrik.eq(metric)], x='Kuota', y='Nilai', color='Pendekatan',
                  markers=True, color_discrete_sequence=palette, title='Kinerja menurut kuota harian')
    fig.update_xaxes(title='Kuota harian (%)')
    fig.update_yaxes(tickformat='.0%', title=metric)
    rcol.plotly_chart(fig)

with queue:
    st.header('Daftar pantauan historis')
    st.caption(f'Mengikuti pilihan periode dan kuota di Laboratorium kuota ({quota}%).')
    strategy = st.selectbox('Strategi pemeringkatan', list(APPROACHES))
    watch = chosen[strategy]
    options = ['Semua hari'] + sorted(watch.hari.dt.strftime('%Y-%m-%d').unique(), reverse=True)
    day = st.selectbox('Hari pemesanan', options)
    query = st.text_input('Cari ID pesanan')
    if day != 'Semua hari':
        watch = watch[watch.hari.dt.strftime('%Y-%m-%d').eq(day)]
    if query.strip():
        watch = watch[watch.order_id.str.contains(query.strip(), case=False, regex=False)]
    selected = watch[['hari','peringkat','order_id','customer_state','promised_delivery_days',
                      APPROACHES[strategy], 'late_flag']].rename(columns={
                          'hari':'Hari (UTC)', 'peringkat':'Peringkat harian', 'customer_state':'Negara bagian',
                          'promised_delivery_days':'Hari yang dijanjikan', 'late_flag':'Label aktual'})
    st.write(f'{count(len(selected))} pesanan dalam tampilan.')
    if selected.empty:
        st.info('Daftar kosong untuk pilihan tersebut.')
    else:
        st.dataframe(selected, hide_index=True)
        download('Unduh daftar pantauan', selected, 'pantauan_olist.csv')

with methods:
    st.header('Definisi dan cakupan')
    st.markdown("""
- **Target.** Pesanan berlabel terlambat apabila tanggal kalender tiba melewati tanggal estimasi.
- **Waktu skor.** Pemrosesan awal setelah estimasi, item, penjual dan ongkir tersedia. Regresi memakai delapan fitur kelompok C dengan pengodean dan skala dari data latih.
- **Aturan bisnis.** Prioritas tertinggi diberikan kepada durasi janji terpendek. Skor seri diurutkan menurut ID pesanan.
- **Recall dan precision.** Recall membagi terlambat terjaring dengan seluruh kasus terlambat. Precision membaginya dengan seluruh pesanan yang dipantau. F1 adalah rerata harmonik keduanya.
- **Akurasi dan ROC-AUC.** Akurasi memakai keputusan masuk daftar pada kuota terpilih. ROC-AUC memakai skor seluruh periode evaluasi.
- **Interpretasi.** Data historis hanya mencakup pesanan berlabel yang memenuhi syarat. Skor membantu menentukan prioritas verifikasi. Pemakaian operasional memerlukan pemeriksaan ketersediaan fitur dan validasi ulang pada pesanan baru.
""")
    st.markdown('[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)')
    st.caption('Metode proyek mengikuti Project_data_scientist(1).ipynb dan CSV siap model.')
