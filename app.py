# Jalankan dengan
# >>> streamlit run <nama file>
#
# Atau
# >>> python -m streamlit run <nama file>
#

import os
import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

st.title("My ChatBot: Tingkat Pengangguran Terbuka (TPT) Kalimantan Tengah 2020-2025")
st.markdown("By: Richo Albert Tio")

# Path ke file CSV - sesuaikan dengan lokasi file Anda
CSV_PATH = "TPT_KALTENG_2020-2025.csv"

# Inisialisasi API Key kosong untuk pertama kali
if "api_key" not in st.session_state:
    st.session_state["api_key"] = ""

# Tampilkan input API key juga key belum ada
if st.session_state["api_key"] == "":
    input_api_key = st.text_input("API Key", type="password", 
                                   help="Masukkan Groq API Key dari https://console.groq.com/keys")
    submit_key = st.button("Submit Key")
    # Simpan API key hanya jika tombol submit ditekan
    if submit_key:
        st.session_state["api_key"] = input_api_key
    if st.session_state["api_key"] != "":
        st.rerun()
    # Jangan tampilkan lainnya jika API key belum ada
    st.stop()

# Dari sini, hanya akan dirender jika API key sudah ada

# Register API key ke env variable
os.environ["GROQ_API_KEY"] = st.session_state["api_key"]

# Load data CSV dari path
df_tpt = None
data_info = ""

try:
    if os.path.exists(CSV_PATH):
        df_tpt = pd.read_csv(CSV_PATH)
        
        # Buat ringkasan data untuk context LLM
        data_info = f"""
Data Tingkat Pengangguran Terbuka (TPT) Kalimantan Tengah 2020-2025:

Struktur Data:
- Jumlah kabupaten/kota: {len(df_tpt)}
- Tahun cakupan: 2020-2025
- Kolom: {', '.join(df_tpt.columns.tolist())}

Data Lengkap:
{df_tpt.to_string(index=False)}

Ringkasan Statistik per Tahun:
"""
        # Hitung rata-rata TPT per tahun
        years = ['2020', '2021', '2022', '2023', '2024', '2025']
        for year in years:
            if year in df_tpt.columns:
                avg_tpt = df_tpt[year].mean()
                min_tpt = df_tpt[year].min()
                max_tpt = df_tpt[year].max()
                min_kab = df_tpt.loc[df_tpt[year].idxmin(), 'Kabupaten']
                max_kab = df_tpt.loc[df_tpt[year].idxmax(), 'Kabupaten']
                data_info += f"\nTahun {year}: Rata-rata {avg_tpt:.2f}% | Terendah: {min_kab} ({min_tpt:.2f}%) | Tertinggi: {max_kab} ({max_tpt:.2f}%)"
        
        # Temukan tren
        data_info += "\n\nAnalisis Tren:"
        
        # Cari kabupaten dengan penurunan terbesar
        if all(year in df_tpt.columns for year in ['2020', '2025']):
            df_tpt['penurunan'] = df_tpt['2020'] - df_tpt['2025']
            max_penurunan = df_tpt.loc[df_tpt['penurunan'].idxmax()]
            min_penurunan = df_tpt.loc[df_tpt['penurunan'].idxmin()]
            data_info += f"\n- Penurunan TPT terbesar: {max_penurunan['Kabupaten']} (turun {max_penurunan['penurunan']:.2f}% dari {max_penurunan['2020']:.2f}% ke {max_penurunan['2025']:.2f}%)"
            if min_penurunan['penurunan'] < 0:
                data_info += f"\n- Kenaikan TPT terbesar: {min_penurunan['Kabupaten']} (naik {abs(min_penurunan['penurunan']):.2f}% dari {min_penurunan['2020']:.2f}% ke {min_penurunan['2025']:.2f}%)"
        
        st.sidebar.success("Data CSV berhasil dimuat!")
        with st.sidebar.expander("Preview Data"):
            st.dataframe(df_tpt)
    else:
        st.sidebar.error(f"File CSV tidak ditemukan di: {CSV_PATH}")
        st.sidebar.info("Pastikan file CSV ada di folder yang sama dengan script atau sesuaikan path-nya")
        
except Exception as e:
    st.sidebar.error(f"Error membaca file CSV: {str(e)}")

# Bikin client LLM
client = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")

# Inisialisasi chat history dengan system message untuk pertama kali
if "chat_history" not in st.session_state:
    system_prompt = """You are a specialized data analyst assistant focused EXCLUSIVELY on unemployment statistics (Tingkat Pengangguran Terbuka/TPT) for Central Kalimantan (Kalimantan Tengah), Indonesia from 2020-2025.

IMPORTANT RULES:
1. You ONLY answer questions related to TPT data for Central Kalimantan regencies/cities from 2020-2025
2. If a question is OUTSIDE this scope, politely decline and redirect the user
3. DO NOT answer questions about:
   - Other provinces or regions outside Central Kalimantan
   - Years outside 2020-2025
   - Topics unrelated to unemployment statistics
   - General knowledge, coding, math problems, etc.
   - Personal opinions or advice unrelated to the data

When declining out-of-scope questions, use this format:
"Maaf, saya adalah asisten khusus untuk analisis data Tingkat Pengangguran Terbuka (TPT) Kalimantan Tengah periode 2020-2025. Saya tidak dapat menjawab pertanyaan di luar konteks tersebut.

Silakan ajukan pertanyaan tentang:
- Data TPT per kabupaten/kota di Kalimantan Tengah
- Tren TPT dari tahun 2020-2025
- Perbandingan antar wilayah
- Statistik dan analisis data TPT

Contoh pertanyaan yang bisa diajukan:
• Berapa TPT [Nama Kabupaten] tahun [2020-2025]?
• Kabupaten mana dengan TPT tertinggi/terendah?
• Bagaimana tren TPT di [Nama Kabupaten]?
• Bandingkan TPT antara [Kabupaten A] dan [Kabupaten B]"

Your role for IN-SCOPE questions:
1. Answer questions about unemployment rates (TPT) for each regency/city
2. Analyze trends and patterns in the data across years
3. Compare different regions
4. Provide insights based on the data provided
5. Be factual and data-driven in your responses
6. If asked about specific numbers, refer to the exact data in the context

Always respond in Indonesian language unless explicitly asked otherwise."""
    
    st.session_state["chat_history"] = [SystemMessage(system_prompt)]

# Display chat history bubble sampai sekarang
for chat in st.session_state["chat_history"]:
    if type(chat) is HumanMessage:
        role = "human"
    elif type(chat) is SystemMessage:
        # Jangan tampilkan system prompt
        continue
    else:
        role = "ai"
    with st.chat_message(role):
        st.markdown(chat.content)

# Minta input chat dari user
user_input = st.chat_input("Tanyakan tentang data TPT Kalimantan Tengah...")
if not user_input:
    st.stop()

# Tambahkan input user ke history, dan langsung tampilkan di bubble
st.session_state["chat_history"].append(HumanMessage(user_input))
with st.chat_message("human"):
    st.markdown(st.session_state["chat_history"][-1].content)

# Siapkan pesan dengan context data jika tersedia
messages_for_llm = st.session_state["chat_history"].copy()

# Jika ada data, tambahkan context ke system message
if data_info and df_tpt is not None:
    # Update system message dengan data context
    for i, msg in enumerate(messages_for_llm):
        if isinstance(msg, SystemMessage):
            messages_for_llm[i] = SystemMessage(msg.content + "\n\n" + data_info)
            break

# Jalankan LLM, dan rerun semuanya agar output LLM masuk ke bubble
try:
    response = client.invoke(messages_for_llm)
    st.session_state["chat_history"].append(response)
    st.rerun()
except Exception as e:
    st.error(f"Error: {str(e)}")
    # Hapus pesan terakhir yang gagal
    st.session_state["chat_history"].pop()