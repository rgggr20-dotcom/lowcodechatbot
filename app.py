import os, json, time, uuid
import requests
import streamlit as st

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🗿")
st.title("Chatbot Lapor Kerusakan")

AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CATEGORIES = list(AGENCY_MAP.keys())

# ===== Backend config =====
# Gunakan secrets/env kalau ada; default aman untuk cloud (matikan Ollama).
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
USE_OLLAMA   = (st.secrets.get("USE_OLLAMA", "false").lower() == "true")

HF_TOKEN    = st.secrets.get("HF_API_TOKEN", None)
HF_MODEL_ID = st.secrets.get("HF_MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Bila di cloud & URL localhost, jangan pakai Ollama
if "localhost" in OLLAMA_URL or "127.0.0.1" in OLLAMA_URL:
    USE_OLLAMA = False

DEBUG = st.sidebar.toggle("Debug mode", value=False)

SYSTEM = """Kamu adalah asisten pelapor kerusakan publik di Indonesia.
Tugas: dari teks laporan singkat, tentukan:
- kategori: salah satu dari ["jalan_berlubang","lampu_jalan_mati","rambu_rusak","sampah_menumpuk","tidak_tahu"]
- jalan: nama jalan/gang bila ada (string atau null)
- kota: kota/kabupaten bila ada (string atau null)
- provinsi: provinsi bila ada (string atau null)
- confidence: angka 0.0..1.0 keyakinan kategori
- rationale: ringkas 1-2 kalimat

Kembalikan HANYA JSON murni dengan kunci persis seperti di atas.
Jika ragu kategori, pakai "tidak_tahu".
Jangan menambah teks lain di luar JSON.
"""

def user_prompt(text: str) -> str:
    return f"Teks: {text}\n\nBalas dalam JSON (tanpa markdown):"

def call_ollama(model: str, prompt: str) -> str | None:
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/generate", json={
            "model": model,
            "prompt": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096}
        }, timeout=60)
        resp.raise_for_status()
        return resp.json().get("response","").strip()
    except Exception as e:
        if DEBUG: st.sidebar.write({"ollama_error": str(e)})
        return None

HF_CANDIDATES = [
    # urutan prioritas: secrets dulu, lalu fallback publik
    lambda: st.secrets.get("HF_MODEL_ID","").strip(),
    lambda: "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    lambda: "Qwen/Qwen2.5-3B-Instruct",
]

def call_hf_inference(_unused_model_id: str, prompt: str) -> str | None:
    if not HF_TOKEN: return None
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
        "inputs": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
        "parameters": {"max_new_tokens": 300, "temperature": 0.2}
    }
    for mid_fn in HF_CANDIDATES:
        mid = (mid_fn() or "").strip()
        if not mid: continue
        try:
            r = requests.post(f"https://api-inference.huggingface.co/models/{mid}",
                              headers=headers, json=payload, timeout=60)
            if r.status_code == 404:
                if DEBUG: st.sidebar.write({"hf_try": mid, "status": 404})
                continue
            r.raise_for_status()
            data = r.json()
            if isinstance(data, list) and data and "generated_text" in data[0]:
                out = data[0]["generated_text"]
                return out.split("[ASSISTANT]")[-1].strip()
            if isinstance(data, dict) and isinstance(data.get("generated_text"), str):
                return data["generated_text"].split("[ASSISTANT]")[-1].strip()
            # fallback lain yang kadang muncul
            if isinstance(data, dict) and "choices" in data and data["choices"]:
                txt = data["choices"][0].get("text")
                if txt: return txt.strip()
        except Exception as e:
            if DEBUG: st.sidebar.write({"hf_try": mid, "error": str(e)})
            continue
    return None

def normalize_llm_output(raw_json: dict) -> dict:
    """
    Terima kunci Indonesia/Inggris → kembalikan dalam kunci Inggris:
    {category, street, city, province, confidence, rationale}
    """
    # ambil semua kemungkinan kunci
    cat = raw_json.get("category", raw_json.get("kategori"))
    street = raw_json.get("street", raw_json.get("jalan"))
    city   = raw_json.get("city",   raw_json.get("kota"))
    prov   = raw_json.get("province", raw_json.get("provinsi"))
    conf   = raw_json.get("confidence")
    rat    = raw_json.get("rationale")

    # jaga-jaga: normalisasi tipe
    try:
        conf = float(conf) if conf is not None else 0.5
    except Exception:
        conf = 0.5

    out = {
        "category":  cat if cat in CATEGORIES else "tidak_tahu",
        "street":    street or None,
        "city":      city or None,
        "province":  prov or None,
        "confidence": conf,
        "rationale": rat or "",
    }
    return out

def llm_json(text: str) -> dict | None:
    prompt = user_prompt(text)
    raw = None
    if USE_OLLAMA:
        raw = call_ollama(OLLAMA_MODEL, prompt)
    if raw is None:
        raw = call_hf_inference(HF_MODEL_ID, prompt)
    if raw is None:
        return None
    raw = raw.strip().strip("`").strip()
    try:
        if raw.count("{")>=1 and raw.count("}")>=1:
            raw = raw[raw.find("{"): raw.rfind("}")+1]
        data = json.loads(raw)
        return normalize_llm_output(data)
    except Exception as e:
        if DEBUG: st.sidebar.write({"json_parse_error": str(e), "raw": raw[:500]})
        return None

def ticket_id():
    return "TCK-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()

def agency_from(cat: str):
    return AGENCY_MAP.get(cat, AGENCY_MAP["tidak_tahu"])

def loc_line(d: dict | None):
    if not d: return "(lokasi belum terdeteksi)"
    street = d.get("street") or None
    city   = d.get("city") or None
    prov   = d.get("province") or None
    parts=[]
    if street: parts.append(f"Jalan/Gang: {street}")
    if city:   parts.append(f"Kota/Kab: {city}")
    if prov:   parts.append(f"Provinsi: {prov}")
    return " | ".join(parts) if parts else "(lokasi belum terdeteksi)"

def normalize_yesno(s: str) -> str:
    s = (s or "").strip().lower()
    yes = {"y","ya","yes","ok","oke","kirim","send","iya","yup","lanjut"}
    no  = {"n","no","tidak","jangan","batal","cancel","nggak","ga","gak"}
    if s in yes: return "yes"
    if s in no:  return "no"
    return ""

# ===== State =====
if "messages" not in st.session_state: st.session_state.messages = []
if "pending"  not in st.session_state: st.session_state.pending  = None  # simpan {category, street, city, province, ...}

# render history
for role, content in st.session_state.messages:
    with st.chat_message(role):
        st.write(content)

# ===== Chat Flow =====
user_text = st.chat_input("Tulis laporan Anda (boleh singkat):")
if user_text:
    st.session_state.messages.append(("user", user_text))
    with st.chat_message("user"): st.write(user_text)

    if st.session_state.pending:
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
            st.session_state.messages.append(("assistant","Dibatalkan. Silakan kirim ulang dengan perbaikan."))
            with st.chat_message("assistant"): st.write("Dibatalkan. Silakan kirim ulang dengan perbaikan.")
        else:
            # Klarifikasi → gabungkan & inferensi ulang
            merged = (st.session_state.pending.get("_raw_text","") + ". " + user_text).strip()
            data = llm_json(merged)
            if not data:
                st.session_state.messages.append(("assistant","Maaf, saya belum bisa memahami. Bisa dijelaskan lagi?"))
                with st.chat_message("assistant"): st.write("Maaf, saya belum bisa memahami. Bisa dijelaskan lagi?")
            else:
                st.session_state.pending = {
                    "_raw_text": merged,
                    **data  # sudah normalized ke kunci Inggris
                }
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
        # Permintaan baru → panggil LLM
        data = llm_json(user_text)
        if not data:
            st.session_state.messages.append(("assistant","Maaf, model tidak merespon. Pastikan Ollama aktif atau isi HF_API_TOKEN."))
            with st.chat_message("assistant"): st.write("Maaf, model tidak merespon. Pastikan Ollama aktif atau isi HF_API_TOKEN.")
        else:
            st.session_state.pending = {
                "_raw_text": user_text,
                **data  # {category, street, city, province, confidence, rationale}
            }
            tujuan = agency_from(data["category"])
            reply = (
                f"Kategori: **{data['category']}** (conf {data['confidence']:.2f})\n"
                f"Lokasi: {loc_line(data)}\n"
                f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                f"Kirim sekarang? (y/n)"
            )
            st.session_state.messages.append(("assistant", reply))
            with st.chat_message("assistant"): st.write(reply)

# ===== Debug Panel =====
if DEBUG:
    st.sidebar.markdown("### Diagnostics")
    st.sidebar.write({
        "USE_OLLAMA": USE_OLLAMA,
        "OLLAMA_URL": OLLAMA_URL,
        "OLLAMA_MODEL": OLLAMA_MODEL,
        "HF_MODEL_ID": HF_MODEL_ID,
        "HF_TOKEN?": bool(HF_TOKEN),
        "pending": st.session_state.pending
    })
