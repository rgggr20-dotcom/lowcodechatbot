import os, json, time, uuid, requests
import streamlit as st

# ==============================
# Konfigurasi Streamlit
# ==============================
st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🛠️")
st.title("🛠️ Chatbot Laporan Publik (HF Inference API)")

# ==============================
# Instansi tujuan per kategori
# ==============================
AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CATEGORIES = list(AGENCY_MAP.keys())

# ==============================
# Hugging Face Inference API
# ==============================
HF_TOKEN = st.secrets.get("HF_API_TOKEN", None)
HF_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # ganti model lain jika perlu

SYSTEM = """Kamu adalah asisten laporan publik di Indonesia.
Dari teks laporan singkat, kembalikan JSON dengan format:
{
 "category": "...",   // salah satu ["jalan_berlubang","lampu_jalan_mati","rambu_rusak","sampah_menumpuk","tidak_tahu"]
 "street": "...",     // nama jalan/gang bila ada, string atau null
 "city": "...",       // kota/kabupaten bila ada, string atau null
 "province": "...",   // provinsi bila ada, string atau null
 "confidence": 0.0,   // keyakinan 0..1
 "rationale": "..."   // alasan singkat
}
Jangan tambah teks lain di luar JSON.
"""

def user_prompt(text: str) -> str:
    return f"Teks laporan: {text}\n\nBalas hanya dalam JSON (tanpa markdown)."

def call_hf_inference(model_id: str, text: str) -> dict | None:
    if not HF_TOKEN:
        st.error("⚠️ HF_API_TOKEN belum diatur di secrets.")
        return None
    try:
        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        payload = {
            "inputs": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{user_prompt(text)}\n\n[ASSISTANT]\n",
            "parameters": {"max_new_tokens": 300, "temperature": 0.2}
        }
        r = requests.post(f"https://api-inference.huggingface.co/models/{model_id}",
                          headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()

        # kadang formatnya berupa list
        if isinstance(data, list) and data and "generated_text" in data[0]:
            raw = data[0]["generated_text"]
        elif isinstance(data, dict) and "generated_text" in data:
            raw = data["generated_text"]
        else:
            return None

        raw = raw.strip().strip("`").strip()
        if "{" in raw and "}" in raw:
            raw = raw[raw.find("{"): raw.rfind("}")+1]
        return json.loads(raw)
    except Exception as e:
        st.error(f"[HF Inference Error] {e}")
        return None

# ==============================
# Util
# ==============================
def ticket_id():
    return "TCK-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()

def agency_from(cat: str):
    return AGENCY_MAP.get(cat, AGENCY_MAP["tidak_tahu"])

def loc_line(d: dict | None):
    if not d: return "(lokasi belum terdeteksi)"
    parts=[]
    if d.get("street"):   parts.append(f"Jalan/Gang: {d['street']}")
    if d.get("city"):     parts.append(f"Kota/Kab: {d['city']}")
    if d.get("province"): parts.append(f"Provinsi: {d['province']}")
    return " | ".join(parts) if parts else "(lokasi belum terdeteksi)"

def normalize_yesno(s: str) -> str:
    s = (s or "").strip().lower()
    yes = {"y","ya","yes","ok","oke","kirim","send","iya","lanjut"}
    no  = {"n","no","tidak","batal","cancel"}
    if s in yes: return "yes"
    if s in no:  return "no"
    return ""

# ==============================
# State
# ==============================
if "messages" not in st.session_state: st.session_state.messages = []
if "pending"  not in st.session_state: st.session_state.pending  = None

for role, content in st.session_state.messages:
    with st.chat_message(role): st.write(content)

# ==============================
# Chat loop
# ==============================
user_text = st.chat_input("Tulis laporan Anda...")
if user_text:
    st.session_state.messages.append(("user", user_text))
    with st.chat_message("user"): st.write(user_text)

    if st.session_state.pending:  # sedang menunggu konfirmasi
        ans = normalize_yesno(user_text)
        if ans == "yes":
            p = st.session_state.pending
            tujuan = agency_from(p["category"])
            t = ticket_id()
            sent = (
                f"📨 Terkirim!\n"
                f"• Nomor tiket : {t}\n"
                f"• Tujuan      : {tujuan['nama']} ({tujuan['kontak']})\n"
                f"• Ringkasan   : {p['category']} (conf {p['confidence']:.2f}) | {loc_line(p)}"
            )
            st.session_state.messages.append(("assistant", sent))
            with st.chat_message("assistant"): st.write(sent)
            st.session_state.pending = None
        elif ans == "no":
            st.session_state.pending = None
            st.session_state.messages.append(("assistant", "❌ Dibatalkan. Silakan lapor ulang."))
            with st.chat_message("assistant"): st.write("❌ Dibatalkan. Silakan lapor ulang.")
        else:
            # tambahkan klarifikasi
            merged = (st.session_state.pending.get("_raw_text","") + ". " + user_text).strip()
            data = call_hf_inference(HF_MODEL_ID, merged)
            if not data:
                st.session_state.messages.append(("assistant","Maaf, belum bisa memahami."))
                with st.chat_message("assistant"): st.write("Maaf, belum bisa memahami.")
            else:
                cat = data.get("category","tidak_tahu")
                if cat not in CATEGORIES: cat = "tidak_tahu"
                conf = float(data.get("confidence", 0.5))
                st.session_state.pending = {**data, "_raw_text": merged, "category": cat, "confidence": conf}
                tujuan = agency_from(cat)
                reply = (
                    f"Kategori: **{cat}** (conf {conf:.2f})\n"
                    f"Lokasi: {loc_line(data)}\n"
                    f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                    f"Kirim sekarang? (y/n)"
                )
                st.session_state.messages.append(("assistant", reply))
                with st.chat_message("assistant"): st.write(reply)
    else:  # laporan baru
        data = call_hf_inference(HF_MODEL_ID, user_text)
        if not data:
            st.session_state.messages.append(("assistant","⚠️ Model tidak merespon."))
            with st.chat_message("assistant"): st.write("⚠️ Model tidak merespon.")
        else:
            cat = data.get("category","tidak_tahu")
            if cat not in CATEGORIES: cat = "tidak_tahu"
            conf = float(data.get("confidence", 0.5))
            st.session_state.pending = {**data, "_raw_text": user_text, "category": cat, "confidence": conf}
            tujuan = agency_from(cat)
            reply = (
                f"Kategori: **{cat}** (conf {conf:.2f})\n"
                f"Lokasi: {loc_line(data)}\n"
                f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                f"Kirim sekarang? (y/n)"
            )
            st.session_state.messages.append(("assistant", reply))
            with st.chat_message("assistant"): st.write(reply)
