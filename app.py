import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter

st.set_page_config(page_title="Naive Bayes Investasi", page_icon="📊", layout="wide")
st.title("📊 Klasifikasi Investasi — Naive Bayes")
st.caption("Prototype klasifikasi investasi berdasarkan umur, status, penghasilan, dan hutang konsumtif.")

DATA_DEFAULT = [
["Muda","Lajang","Sedang","Ya","Tidak"],
["Muda","Lajang","Rendah","Ya","Tidak"],
["Muda","Lajang","Rendah","Tidak","Ya"],
["Muda","Menikah","Sedang","Ya","Ya"],
["Muda","Menikah","Rendah","Ya","Tidak"],
["Paruh Baya","Lajang","Tinggi","Ya","Tidak"],
["Paruh Baya","Lajang","Sedang","Ya","Tidak"],
["Paruh Baya","Lajang","Rendah","Tidak","Ya"],
["Paruh Baya","Menikah","Tinggi","Ya","Ya"],
["Paruh Baya","Menikah","Sedang","Ya","Ya"],
["Paruh Baya","Menikah","Sedang","Tidak","Ya"],
["Paruh Baya","Menikah","Rendah","Ya","Ya"],
["Tua","Lajang","Tinggi","Ya","Tidak"],
["Tua","Lajang","Tinggi","Tidak","Ya"],
["Tua","Lajang","Rendah","Tidak","Tidak"],
["Tua","Menikah","Tinggi","Ya","Ya"],
["Tua","Menikah","Sedang","Ya","Tidak"],
["Tua","Menikah","Sedang","Tidak","Ya"],
["Tua","Menikah","Rendah","Ya","Tidak"],
]
COLS=["Umur","Status","Penghasilan","Hutang Konsumtif","Investasi"]
FEATURES=COLS[:-1]
CLASSES=["Ya","Tidak"]

def classify(data, query, alpha=1):
    n=len(data); class_counts=data[COLS[-1]].value_counts()
    logs={}; details={}
    for c in CLASSES:
        nc=int(class_counts.get(c,0))
        prior=(nc+alpha)/(n+alpha*len(CLASSES))
        lp=np.log(prior); details[c]={"Prior":prior,"Atribut":{}}
        for f in FEATURES:
            # Kategori dihitung dari seluruh dataset, menjaga ruang kategori tetap konsisten.
            k=data[f].nunique()
            count=int(((data[COLS[-1]]==c)&(data[f]==query[f])).sum())
            p=(count+alpha)/(nc+alpha*k)
            details[c]["Atribut"][f]={"count":count,"kelas_count":nc,"kategori":k,"prob":p}
            lp+=np.log(p)
        logs[c]=lp
    vals={c:np.exp(logs[c]-max(logs.values())) for c in CLASSES}
    total=sum(vals.values())
    probs={c:vals[c]/total for c in CLASSES}
    return probs,details

with st.sidebar:
    st.header("Dataset")
    uploaded=st.file_uploader("Unggah CSV (kolom sesuai dataset)", type=["csv"])
    st.caption("Jika tidak mengunggah file, aplikasi menggunakan 19 data latihan dari tugas.")
    alpha=st.number_input("Laplace smoothing (alpha)",min_value=0.0,value=1.0,step=0.5)
    st.caption("Alpha=1 mencegah probabilitas nol.")

if uploaded:
    data=pd.read_csv(uploaded)
    if set(COLS).issubset(data.columns):
        data=data[COLS].dropna().astype(str)
    else:
        st.error("CSV harus memiliki kolom: "+", ".join(COLS))
        st.stop()
else:
    data=pd.DataFrame(DATA_DEFAULT,columns=COLS)

st.subheader("Dataset pelatihan")
st.dataframe(data,use_container_width=True)
c1,c2,c3=st.columns(3)
c1.metric("Jumlah data",len(data))
c2.metric("Investasi Ya",int((data["Investasi"]=="Ya").sum()))
c3.metric("Investasi Tidak",int((data["Investasi"]=="Tidak").sum()))

st.subheader("Prediksi data baru")
a,b=st.columns(2)
with a:
    umur=st.selectbox("Umur",sorted(data["Umur"].unique(),key=lambda x:["Muda","Paruh Baya","Tua"].index(x) if x in ["Muda","Paruh Baya","Tua"] else x))
    status=st.selectbox("Status",data["Status"].unique())
with b:
    penghasilan=st.selectbox("Penghasilan",data["Penghasilan"].unique())
    hutang=st.selectbox("Hutang Konsumtif",data["Hutang Konsumtif"].unique())
query={"Umur":umur,"Status":status,"Penghasilan":penghasilan,"Hutang Konsumtif":hutang}
if st.button("Hitung prediksi",type="primary"):
    probs,details=classify(data,query,alpha)
    hasil=max(probs,key=probs.get)
    st.success(f"Prediksi kelas Investasi: **{hasil}**")
    st.write("Probabilitas hasil (dinormalisasi):")
    st.progress(float(probs["Ya"]),text=f"Ya: {probs['Ya']:.4%}")
    st.progress(float(probs["Tidak"]),text=f"Tidak: {probs['Tidak']:.4%}")
    st.subheader("Rincian probabilitas")
    for cls in CLASSES:
        with st.expander(f"Perhitungan kelas {cls}"):
            st.write(f"Prior P({cls}) = {details[cls]['Prior']:.6f}")
            for f in FEATURES:
                d=details[cls]["Atribut"][f]
                st.write(f"P({f}={query[f]} | Investasi={cls}) = ({d['count']} + {alpha}) / ({d['kelas_count']} + {alpha} × {d['kategori']}) = **{d['prob']:.6f}**")
            st.write(f"Probabilitas akhir = **{probs[cls]:.4%}**")

st.subheader("Evaluasi sederhana (Leave-One-Out)")
# Prediksi setiap baris menggunakan 18 baris lainnya; bukan evaluasi independen eksternal.
actual=[]; predicted=[]
for idx in range(len(data)):
    train=data.drop(data.index[idx]).reset_index(drop=True)
    row=data.iloc[idx]
    qrow={f:row[f] for f in FEATURES}
    p,_=classify(train,qrow,alpha)
    predicted.append(max(p,key=p.get)); actual.append(row["Investasi"])
acc=sum(x==y for x,y in zip(actual,predicted))/len(actual) if actual else 0
st.metric("Akurasi LOOCV",f"{acc:.2%}")
cm=pd.DataFrame([[sum(a==c and p==c2 for a,p in zip(actual,predicted)) for c2 in CLASSES] for c in CLASSES],index=CLASSES,columns=CLASSES)
cm.index.name="Aktual"; cm.columns.name="Prediksi"
st.write("Confusion Matrix (baris=aktual, kolom=prediksi)")
st.dataframe(cm)
st.caption("Evaluasi Leave-One-Out pada dataset kecil ini hanya indikasi awal. Hasil dapat berubah jika dataset diperbesar atau data berbeda.")
