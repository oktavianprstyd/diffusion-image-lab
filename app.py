import streamlit as st
import torch
import numpy as np
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import logic
from PIL import Image, ImageDraw, ImageOps, ImageFilter

# Config
st.set_page_config(page_title="StudioAI | Lunar Art Lab", layout="wide", page_icon="🌙")

st.markdown(
    """<style>
    .stApp {background: linear-gradient(155deg, #0b1120 0%, #101b31 55%, #17223b 100%);}
    [data-testid="stSidebar"] {background: #111a2c; border-right: 1px solid #30415e;}
    .block-container {max-width: 1320px; padding-top: 2rem;}
    .studio-hero {padding: 1.5rem 1.8rem; margin-bottom: 1.4rem;
        border: 1px solid #3e5373; border-radius: 22px;
        background: linear-gradient(115deg, #172b4b, #24395e 65%, #244661);}
    .studio-eyebrow {color: #80ddf5; font-size: .82rem; font-weight: 700;
        letter-spacing: .16em; text-transform: uppercase;}
    .studio-hero h1 {color: #f5f8ff; font-size: clamp(2rem, 4vw, 3.3rem);
        line-height: 1.1; margin: .45rem 0;}
    .studio-hero p {color: #c2d3e9; margin: 0; font-size: 1rem;}
    .stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {
        background: #19a9c6; color: #08131f; border: 0; font-weight: 700; border-radius: 10px;}
    .stButton button[kind="primary"]:hover, .stFormSubmitButton button[kind="primary"]:hover {
        background: #70d9e9; color: #08131f;}
    [data-testid="stTabs"] button {font-weight: 700;}
    </style>""",
    unsafe_allow_html=True,
)

# Load Models
@st.cache_resource
def get_models():
    return logic.load_models_cached()

st.markdown(
    """<div class="studio-hero">
    <div class="studio-eyebrow">Generative AI · Lunar Art Lab</div>
    <h1>🌙 StudioAI</h1>
    <p>Buat ilustrasi astronaut di bulan, lalu sempurnakan gambar dengan inpainting dan outpainting.</p>
    </div>""",
    unsafe_allow_html=True,
)

def load_models_or_stop():
    try:
        return get_models()
    except Exception as error:
        st.error(f"Model gagal dimuat: {error}")
        st.stop()

with st.sidebar:
    st.header("⚙️ Pengaturan")
    st.caption("Atur kualitas dan komposisi sebelum membuat gambar.")
    # Basic
    steps = st.slider("Quality Steps", 15, 120, 50)
    cfg = st.slider("Creativity (CFG)", 1.0, 20.0, 7.5)
    seed = st.number_input("Seed Control", value=222)

    st.divider()

    # Skilled
    st.subheader("🚀 Advanced")
    scheduler_name = st.selectbox("Scheduler", ["PNDM", "Euler A", "DPM++", "DDIM"])
    num_images = st.slider("Batch Size (Jumlah Gambar)", 1, 4, 1)

    st.divider()
    st.caption("Pada runtime CPU, generasi gambar dapat memerlukan beberapa menit.")
    if st.button("🧹 Clear Memory"):
        logic.flush_memory()
        st.toast("Memory Cleared!")

# Tab (fitur) yang tersedia
tab_gen, tab_edit = st.tabs(["✨ GENERATE", "🛠️ EDIT"])

# Tab Generate
with tab_gen:
    c1, c2 = st.columns([1, 1], gap="large")

    # Input
    with c1:
        st.subheader("✍️ Deskripsi gambar")
        with st.form(key="gen_form"):
            prompt = st.text_area(
                "Prompt",
                "An illustrated astronaut with a white spacesuit and simple outlined helmet standing on a realistic "
                "textured flat moon plain, Earth rising in the background, black starry sky, clean 2D digital art, "
                "soft natural lighting",
                height=140,
            )
            neg_prompt = st.text_input(
                "Negative Prompt",
                "photorealistic, realistic, photograph, 3d render, messy, blurry, low quality, "
                "bad art, ugly, sketch, grainy, unfinished, chromatic aberration",
            )

            submit_gen = st.form_submit_button("🚀 Initialize Generation", type="primary")

        if submit_gen:
            with st.spinner("Processing Image"):
                pipe_txt2img, _ = load_models_or_stop()
                logic.flush_memory()

                generated_list = logic.generate_image(
                    pipe_txt2img, prompt, neg_prompt, seed, steps, cfg, num_images, scheduler_name
                )

                st.session_state['generated_images'] = generated_list

                # Ini mencegah error "List has no attribute .size" di Tab Edit.
                if generated_list:
                    st.session_state['current_image'] = generated_list[0]
                    st.session_state.pop('previous_image', None)
                    st.session_state.pop('last_edit', None)

            # Refresh halaman untuk update tampilan
            st.rerun()

    # Output
    with c2:
        st.subheader("🖼️ Hasil gambar")

        if 'generated_images' in st.session_state:
            imgs = st.session_state['generated_images']

            # Batch image: ada lebih dari 1 gambar
            if len(imgs) > 1:
                cols = st.columns(2) # Grid 2 Kolom
                for idx, img in enumerate(imgs):
                    with cols[idx % 2]:
                        st.image(img, caption=f"Img {idx+1}", width="stretch")

                        # Tombol Pilih Gambar untuk diedit
                        if st.button(f"Select Img {idx+1}", key=f"sel_{idx}"):
                             st.session_state['current_image'] = img
                             st.session_state.pop('previous_image', None)
                             st.session_state.pop('last_edit', None)
                             st.toast(f"✅ Image {idx+1} Selected for Editing!")

            # Single Image
            elif len(imgs) == 1:
                st.image(imgs[0], caption="Result", width="stretch")

        else:
            st.info("Gambar akan tampil di sini. Tulis prompt, lalu tekan Initialize Generation.")


# Tab Edit (Inpainting dan Outpainting)
with tab_edit:
    if 'current_image' in st.session_state:
        source_img = st.session_state['current_image']

        # Validasi tipe data
        if isinstance(source_img, list):
            st.warning("⚠️ Terdeteksi List Gambar. Mengambil gambar pertama secara otomatis.")
            source_img = source_img[0]
            st.session_state['current_image'] = source_img

        W, H = source_img.size

        if 'previous_image' in st.session_state:
            st.success(f"{st.session_state.get('last_edit', 'Edit')} selesai. Hasil siap diedit lagi.")
            before_col, after_col = st.columns(2, gap="large")
            with before_col:
                st.image(st.session_state['previous_image'], caption="Sebelum", width="stretch")
            with after_col:
                st.image(source_img, caption="Sesudah", width="stretch")

        # Pilihan Mode
        mode = st.radio("Select Mode:", ["Inpainting (Edit Objek)", "Outpainting (Zoom Out)"], horizontal=True)
        st.divider()

        # Mode Inpainting
        if mode == "Inpainting (Edit Objek)":
            col_tools, col_result = st.columns([1, 1], gap="large")

            # Logic Reset Canvas: Agar coretan hilang setelah generate
            if 'canvas_key' not in st.session_state:
                st.session_state['canvas_key'] = 0

            img_id = str(id(source_img))

            dynamic_key = f"canvas_{st.session_state['canvas_key']}_{img_id}"

            with col_tools:
                st.subheader("✍️ Draw Mask")
                st.caption("Warnai area yang ingin diubah.")

                # Widget Canvas
                canvas_result = st_canvas(
                    fill_color="rgba(255, 0, 255, 1.0)",
                    stroke_width=20,
                    stroke_color="#FF00FF",
                    background_image=source_img,
                    update_streamlit=True,
                    height=H, width=W,
                    drawing_mode="freedraw",
                    return_image_data=True,
                    key=dynamic_key
                )

            with col_result:
                st.subheader("Settings")

                # Form Input
                with st.form("inpaint_input"):
                    edit_prompt = st.text_input("Prompt Baru (Ganti jadi apa?)", "a pair of sunglasses")
                    strength = st.slider("Strength (Seberapa kuat perubahannya?)", 0.1, 1.0, 0.85)
                    submit_inpaint = st.form_submit_button("⚡ Execute Inpainting", type="primary")

                # Logic Eksekusi
                if submit_inpaint:
                    if canvas_result.image_data is not None and canvas_result.json_data and canvas_result.json_data.get("objects"):

                        with st.spinner("Processing Inpainting..."):
                            _, pipe_inpaint = load_models_or_stop()
                            logic.flush_memory()

                            # Proses Masker
                            # Warna magenta membedakan sapuan kuas dari background gambar.
                            painted = canvas_result.image_data[:, :, :3]
                            magenta = ((painted[:, :, 0] > 180) &
                                       (painted[:, :, 1] < 130) &
                                       (painted[:, :, 2] > 180))
                            mask_data = magenta.astype(np.uint8) * 255
                            mask_image = Image.fromarray(mask_data, mode="L")

                            # Samakan ukuran mask dengan gambar asli (PENTING!)
                            if mask_image.size != source_img.size:
                                mask_image = mask_image.resize(source_img.size, resample=Image.NEAREST)

                            # Menebalkan atau mempertegas Masker
                            mask_image = mask_image.filter(ImageFilter.MaxFilter(15))

                            # Tampilkan Masker yang akan dilihat model
                            with st.expander("🕵️ Lihat Masker Final (Debug)"):
                                st.image(mask_image, caption="Masker Tajam (Tanpa Blur)", width=200)

                            try:
                                result_img = logic.run_inpainting(
                                    pipe_inpaint, source_img, mask_image, edit_prompt, strength
                                )

                                st.session_state['previous_image'] = source_img.copy()
                                st.session_state['current_image'] = result_img
                                st.session_state['last_edit'] = 'Inpainting'
                                st.session_state['canvas_key'] = int(st.session_state.get('canvas_key', 0)) + 1
                                st.success("Inpainting Selesai!")
                                st.rerun()

                            except Exception as e:
                                st.error(f"Error pada logic: {e}")
                    else:
                        st.warning("⚠️ Silakan coret gambar terlebih dahulu!")

        # Mode Outpainting
        elif mode == "Outpainting (Zoom Out)":
            c_out_1, c_out_2 = st.columns([1, 1], gap="large")

            with c_out_1:
                st.subheader("Original")
                st.image(source_img, caption="Gambar saat ini", width="stretch")

            with c_out_2:
                st.subheader("Expansion")
                with st.form("outpaint_input"):
                    st.info("Gambar akan diperluas 64px ke segala arah.")
                    out_prompt = st.text_input(
                        "Prompt Deskriptif (Jelaskan gambar UTUH)",
                        "wide angle view of [masukkan prompt awal], detailed background, 8k"
                    )
                    submit_outpaint = st.form_submit_button("🔍 Zoom Out (Expand)", type="primary")

                if submit_outpaint:
                    with st.spinner("Expanding Canvas..."):
                        _, pipe_inpaint = load_models_or_stop()
                        logic.flush_memory()
                        try:
                            # Siapkan Canvas & Mask (Logic dari kode siswa di atas)
                            final_result = logic.run_outpainting(
                                pipe_inpaint, source_img, out_prompt
                            )
                            st.session_state['previous_image'] = source_img.copy()
                            st.session_state['current_image'] = final_result
                            st.session_state['last_edit'] = 'Zoom out'
                            st.rerun()

                        except Exception as e:
                            st.error(f"Error pada logic Outpainting: {e}")
                            st.caption("Pastikan fungsi prepare_outpainting di logic.py sudah benar.")

    else:
        # Tampilan jika belum ada gambar sama sekali
        st.info("👈 Belum ada gambar. Silakan ke Tab 'GENERATE' dan buat gambar dulu.")
