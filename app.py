import os, json, time, uuid, re, requests
import streamlit as st

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🛠️")
st.title("🛠️ Chatbot Laporan Publik (HF Inference API)")

HF_TOKEN   = st.secrets.get("HF_API_TOKEN", "").strip()
MODEL_ID   = "microsoft/Phi-3-mini-4k-instruct"  # FIXED model
API_URL    = f"https://api-inference.huggingface.co/models/{MODEL_ID}"

DEBUG = st.sidebar.toggle("Debug mode", value=False)

AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CAT_SET = set(AGENCY_MAP.keys())

SYSTEM = (
    "Kamu adalah asisten pelapor kerusakan publik di Indonesia.\n"
    "Dari teks laporan singkat, kembalikan HANYA JSON murni dengan kunci persis:\n"
    '{\n'
    '  "category": "jalan_berlubang" | "lampu_jalan_mati" | "rambu_rusak" | "sampah_menumpuk" | "tidak_tahu",\n'
    '  "street": string|null,\n'
    '  "city": string|null,\n'
    '  "province": string|null,\n'
    '  "confidence": float (0.0..1.0),\n'
    '  "rationale": string (1-2 kalimat ringkas)\n'
    '}\n'
    "Jika ragu kategori, gunakan \"tidak_tahu\". Jangan keluarkan teks di luar JSON."
)

def ticket_id() -> str:
    return "TCK-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()

def agency_from(cat: str):
    return AGENCY_MAP.get(cat, AGENCY_MAP["tidak_tahu"])

def loc_line(d: dict | None) -> str:
    if not d: return "(lokasi belum terdeteksi)"
    parts=[]
    if d.get("street"):   parts.append(f"Jalan/Gang: {d['street']}")
    if d.get("city"):     parts.append(f"Kota/Kab: {d['city']}")
    if d.get("province"): parts.append(f"Provinsi: {d['province']}")
    return " | ".join(parts) if parts else "(lokasi belum terdeteksi)"

def normalize_yesno(s: str) -> str:
    s = (s or "").strip().lower()
    if s in {"y","ya","yes","ok","oke","kirim","send","iya","yup","lanjut"}: return "yes"
    if s in {"n","no","tidak","jangan","batal","cancel","nggak","ga","gak"}:  return "no"
    return ""

def user_prompt(text: str) -> str:
    return f"Teks: {text}\n\nBalas HANYA JSON (tanpa markdown):"

def _extract_json_block(text: str) -> str | None:
    s = (text or "").strip().strip("`").strip()
    # ambil blok { ... } paling besar
    if "{" in s and "}" in s:
        s = s[s.find("{"): s.rfind("}")+1]
    m = re.search(r"\{[\s\S]*\}", s)
    return m.group(0) if m else None

def _normalize_llm_json(data: dict) -> dict:
    # toleransi nama kunci
    cat = data.get("category", data.get("kategori"))
    stt = data.get("street",   data.get("jalan"))
    cty = data.get("city",     data.get("kota"))
    prv = data.get("province", data.get("provinsi"))
    conf = data.get("confidence", 0.5)
    try: conf = float(conf)
    except: conf = 0.5
    if cat not in CAT_SET: cat = "tidak_tahu"
    # kosongkan string -> None (kecuali rationale)
    for k in ("street","city","province","rationale"):
        if isinstance(data.get(k), str) and not data[k].strip():
            data[k] = None if k != "rationale" else ""
    return {
        "category": cat, "street": stt, "city": cty, "province": prv,
        "confidence": conf, "rationale": data.get("rationale","")
    }

def hf_generate(text: str) -> tuple[int, str|None]:
    if not HF_TOKEN:
        return (401, None)
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {
        "inputs": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{user_prompt(text)}\n\n[ASSISTANT]\n",
        "parameters": {"max_new_tokens": 320, "temperature": 0.15, "return_full_text": False},
        "options": {"wait_for_model": True}
    }
    try:
        r = requests.post(API_URL, headers=headers, json=payload, timeout=120)
        status = r.status_code
        if status != 200:
            return (status, None)
        data = r.json()
        # format umum: list dengan generated_text
        if isinstance(data, list) and data and "generated_text" in data[0]:
            return (status, data[0]["generated_text"])
        if isinstance(data, dict) and "generated_text" in data:
            return (status, data["generated_text"])
        # fallback: jika provider balas string
        if isinstance(data, str):
            return (status, data)
        return (status, None)
    except Exception as e:
        if DEBUG: st.sidebar.write({"hf_exc": str(e)})
        return (599, None)

def infer_json(text: str) -> dict | None:
    code, raw = hf_generate(text)
    if DEBUG: st.sidebar.write({"infer_status": code})
    if code == 401:
        st.error("HF_API_TOKEN tidak ditemukan atau tidak valid (scope Read).")
        return None
    if code == 404:
        st.error(f"Model {MODEL_ID} tidak tersedia di Inference API (404). Ganti model.")
        return None
    if code == 503:
        st.warning("Model sedang warming-up (503). Coba kirim lagi sebentar.")
        return None
    if code != 200 or not raw:
        return None
    jb = _extract_json_block(raw) or raw
    try:
        data = json.loads(jb)
    except Exception:
        if DEBUG: st.sidebar.write({"json_parse_error": True, "raw": raw[:400]})
        return None
    return _normalize_llm_json(data)

if "messages" not in st.session_state: st.session_state.messages = []
if "pending"  not in st.session_state: st.session_state.pending  = None

for role, content in st.session_state.messages:
    with st.chat_message(role): st.write(content)

user_text = st.chat_input("Tulis laporan Anda (mis. 'jalan berlubang di Jalan Melati, Kota Bandung').")
if user_text:
    st.session_state.messages.append(("user", user_text))
    with st.chat_message("user"): st.write(user_text)

    if st.session_state.pending:
        ans = normalize_yesno(user_text)
        if ans == "yes":
            p = st.session_state.pending
            t = ticket_id()
            tujuan = agency_from(p["category"])
            msg = (
                f"📨 Terkirim!\n"
                f"• Nomor tiket : {t}\n"
                f"• Tujuan      : {tujuan['nama']} ({tujuan['kontak']})\n"
                f"• Ringkasan   : {p['category']} (conf {p['confidence']:.2f}) | {loc_line(p)}"
            )
            st.session_state.messages.append(("assistant", msg))
            with st.chat_message("assistant"): st.write(msg)
            st.session_state.pending = None
        elif ans == "no":
            st.session_state.pending = None
            st.session_state.messages.append(("assistant","❌ Dibatalkan. Silakan kirim ulang."))
            with st.chat_message("assistant"): st.write("❌ Dibatalkan. Silakan kirim ulang.")
        else:
            # anggap ini klarifikasi → gabungkan konteks & infer ulang
            merged = (st.session_state.pending.get("_raw_text","") + ". " + user_text).strip()
            data = infer_json(merged)
            if not data:
                msg = "Model belum merespons atau JSON tidak valid. Lengkapi kategori/jalan/kota/provinsi."
                st.session_state.messages.append(("assistant", msg))
                with st.chat_message("assistant"): st.write(msg)
            else:
                st.session_state.pending = {"_raw_text": merged, **data}
                tujuan = agency_from(data["category"])
                reply = (
                    f"Kategori: **{data['category']}** (conf {data['confidence']:.2f})\n"
                    f"Lokasi: {loc_line(data)}\n"
                    f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                    f"Kirim sekarang? (y/n)"
                )
                st.session_state.messages.append(("assistant", reply))
                with st.chat_message("assistant"): st.write(reply)
    else:
        data = infer_json(user_text)
        if not data:
            msg = (
                "⚠️ Gagal mengambil hasil dari Inference API.\n"
                "- Pastikan HF_API_TOKEN (Read) ada di Secrets.\n"
                "- Model tidak gated & tersedia: microsoft/Phi-3-mini-4k-instruct.\n"
                "- Jika 503, coba kirim ulang (warm-up)."
            )
            st.session_state.messages.append(("assistant", msg))
            with st.chat_message("assistant"): st.write(msg)
        else:
            st.session_state.pending = {"_raw_text": user_text, **data}
            tujuan = agency_from(data["category"])
            reply = (
                f"Kategori: **{data['category']}** (conf {data['confidence']:.2f})\n"
                f"Lokasi: {loc_line(data)}\n"
                f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                f"Kirim sekarang? (y/n)"
            )
            st.session_state.messages.append(("assistant", reply))
            with st.chat_message("assistant"): st.write(reply)

if DEBUG:
    st.sidebar.markdown("### Diagnostics")
    st.sidebar.write({
        "MODEL_ID": MODEL_ID,
        "HF_TOKEN?": bool(HF_TOKEN),
        "pending": st.session_state.pending
    })
    if st.sidebar.button("Self-test"):
        sample = "Ada jalan berlubang di Jalan Melati, Kota Bandung, Jawa Barat"
        st.sidebar.write({"self_test": infer_json(sample)})
