"""
app.py — Agentic AI Data Analyst
Components: 1-Ingestion · 2-Profiler · 3-ML Engine
Run: streamlit run app.py
"""
import io, json
import numpy as np
import streamlit as st
import matplotlib as plt
import pandas as pd
from ingestion import IngestionManager, IngestionResult
from profiler  import ProfilerAgent
from ml_engine import MLEngine
from agents       import SQLAgent, CleaningAgent, CodeAgent, InsightAgent
from orchestrator import Orchestrator
from output       import ExportManager

st.set_page_config(page_title="Agentic Data Analyst",
                   page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")

for k,v in [("result",None),("all_results",[]),("profile",None),
            ("rec",None),("ml_result",None),("active_page","Ingest"),
            ("clean_result",None),("sql_result",None),("code_result",None),
            ("insight_result",None),("api_key",""),
            ("orch_plan",None),("orch_report",None)]:
    if k not in st.session_state: st.session_state[k] = v

mgr    = IngestionManager()
pa     = ProfilerAgent()
engine = MLEngine()
PAGES  = ["Ingest","Profile & ML Selector","ML Engine","Specialist Agents","AI Orchestrator","Output Layer"]

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Agentic Analyst")
    st.divider()
    page = st.radio("Navigate", PAGES,
                    index=PAGES.index(st.session_state.active_page))
    st.session_state.active_page = page
    st.divider()
    st.caption("Build order")
    for icon,label in [("✅","Data ingestion"),("✅","Data profiler"),
                       ("✅","ML engine"),("✅","Specialist agents"),
                       ("✅","AI orchestrator"),("✅","Output layer")]:
        st.caption(f"{icon} {label}")
    if st.session_state.result and st.session_state.result.success:
        r = st.session_state.result
        st.divider(); st.caption("Loaded data")
        st.caption(f"📊 {r.row_count:,} rows · {r.col_count} cols")

# ═══════════════════════════════════════════════════════════════
# PAGE 1 — INGEST
# ═══════════════════════════════════════════════════════════════
if page == "Ingest":
    st.title("Data Ingestion Layer")
    st.markdown("Load data from any source into a unified DataFrame.")
    src = st.radio("Select data source",
        ["CSV / Excel","SQL Database","REST API","PDF / Document"],
        horizontal=True)
    result = None

    if src == "CSV / Excel":
        up = st.file_uploader("Upload file",
            type=["csv","tsv","txt","xlsx","xls","xlsm"])
        pd_ = st.toggle("Auto-parse date columns", value=True)
        sn  = 0
        if up:
            ext = up.name.rsplit(".",1)[-1].lower()
            if ext in ("xlsx","xls","xlsm"):
                raw = up.read()
                sh  = mgr.get_excel_sheets(io.BytesIO(raw))
                if sh: sn = st.selectbox("Sheet",sh)
                up = io.BytesIO(raw)
            if st.button("Load data",type="primary",use_container_width=True):
                with st.spinner("Reading…"):
                    fn = up.name if hasattr(up,"name") else "file.csv"
                    result = mgr.load_file(up, fn, sheet_name=sn, parse_dates=pd_)

    elif src == "SQL Database":
        dbt = st.selectbox("Database",["SQLite (file)","PostgreSQL","MySQL"])
        if dbt=="SQLite (file)":
            sp=st.text_input("Path",placeholder="/path/to/db.db")
            cs=f"sqlite:///{sp}" if sp else "sqlite:///:memory:"
        elif dbt=="PostgreSQL":
            c1,c2,c3,c4=st.columns([3,2,1,2])
            h=c1.text_input("Host","localhost"); p2=c2.text_input("Port","5432")
            d=c3.text_input("DB","mydb"); u=c4.text_input("User","postgres")
            pw=st.text_input("Password",type="password")
            cs=f"postgresql+psycopg2://{u}:{pw}@{h}:{p2}/{d}"
        else:
            c1,c2,c3,c4=st.columns([3,2,1,2])
            h=c1.text_input("Host","localhost"); p2=c2.text_input("Port","3306")
            d=c3.text_input("DB","mydb"); u=c4.text_input("User","root")
            pw=st.text_input("Password",type="password")
            cs=f"mysql+pymysql://{u}:{pw}@{h}:{p2}/{d}"
        qm=st.radio("Load by",["Table name","Custom SQL"],horizontal=True)
        if qm=="Table name":
            ct,cb=st.columns([3,1])
            if cb.button("List tables"):
                st.session_state["sql_tables"]=mgr.list_sql_tables(cs)
            tl=st.session_state.get("sql_tables",[])
            tbl=ct.selectbox("Table",tl) if tl else ct.text_input("Table")
            lim=st.number_input("Row limit",value=10000,min_value=1)
            if st.button("Load data",type="primary",use_container_width=True):
                with st.spinner(): result=mgr.load_sql(cs,table=tbl,limit=lim)
        else:
            q=st.text_area("SQL",height=100)
            if st.button("Run",type="primary",use_container_width=True):
                with st.spinner(): result=mgr.load_sql(cs,query=q)

    elif src == "REST API":
        cm,cu=st.columns([1,4])
        meth=cm.selectbox("Method",["GET","POST"]); url=cu.text_input("URL","")
        with st.expander("Auth & options"):
            at=st.selectbox("Auth",["none","bearer","api_key","basic"])
            tok=st.text_input("Token",type="password") if at in("bearer","api_key") else ""
            akh=st.text_input("Header","X-API-Key") if at=="api_key" else "X-API-Key"
            bu=st.text_input("Username") if at=="basic" else ""
            bp=st.text_input("Pass",type="password") if at=="basic" else ""
            pr=st.text_area("Params (JSON)",height=60); jp=st.text_input("JSON path","")
            pag=st.toggle("Paginate",False)
        def _j(r):
            try: return json.loads(r) if r.strip() else {}
            except: return {}
        if st.button("Fetch",type="primary",use_container_width=True):
            if not url: st.error("Enter a URL.")
            else:
                with st.spinner():
                    result=mgr.load_api(url,method=meth,params=_j(pr),
                        auth_type=at,auth_token=tok,api_key_header=akh,
                        basic_user=bu,basic_pass=bp,json_data_path=jp,paginate=pag)

    elif src == "PDF / Document":
        pf=st.file_uploader("Upload PDF",type=["pdf"])
        em=st.selectbox("Mode",["auto","tables","text"])
        if pf and st.button("Extract",type="primary",use_container_width=True):
            with st.spinner(): result=mgr.load_pdf(pf,pf.name,extract_mode=em)

    if result is not None:
        st.session_state.result=result
        if result.success: st.session_state.all_results.append(result)

    if st.session_state.result:
        res=st.session_state.result; st.divider()
        if not res.success:
            st.error(f"Ingestion failed — {res.error}")
        else:
            c1,c2,c3=st.columns(3)
            c1.metric("Source",res.source.split("·")[0].strip())
            c2.metric("Rows",f"{res.row_count:,}"); c3.metric("Columns",res.col_count)
            for w in res.warnings: st.warning(w)
            t1,t2,t3=st.tabs(["Preview","Schema","Statistics"])
            with t1:
                n=st.slider("Rows",5,min(200,res.row_count),20)
                st.dataframe(res.df.head(n),use_container_width=True)
                st.download_button("Download CSV",
                    res.df.to_csv(index=False).encode(),"data.csv","text/csv")
            with t2:
                st.dataframe(pd.DataFrame([{
                    "Column":c,"Type":str(res.df[c].dtype),
                    "Nulls":int(res.df[c].isna().sum()),
                    "Unique":int(res.df[c].nunique()),
                    "Sample":str(res.df[c].dropna().iloc[0])[:50]
                              if res.df[c].notna().any() else "—"}
                    for c in res.df.columns]),use_container_width=True)
            with t3:
                num=res.df.select_dtypes(include="number")
                st.dataframe(num.describe().T.round(3),use_container_width=True) \
                    if not num.empty else st.info("No numeric columns.")
            st.divider()
            if st.button("Profile this data →",type="primary",use_container_width=True):
                st.session_state.active_page="Profile & ML Selector"; st.rerun()

# ═══════════════════════════════════════════════════════════════
# PAGE 2 — PROFILER
# ═══════════════════════════════════════════════════════════════
elif page == "Profile & ML Selector":
    st.title("Data Profiler Agent")
    st.markdown("Analyses your data and recommends the best ML technique.")
    if not st.session_state.result or not st.session_state.result.success:
        st.warning("No data loaded. Go to **Ingest** first."); st.stop()
    df=st.session_state.result.df
    c1,c2=st.columns(2)
    with c1:
        tc=st.selectbox("Target column",["Auto-detect"]+list(df.columns))
        target_col=None if tc=="Auto-detect" else tc
    with c2:
        ML_TECHNIQUES = [
            "── Classification ──",
            "Logistic Regression",
            "Decision Tree",
            "Random Forest Classifier",
            "Gradient Boosting Classifier",
            "XGBoost Classifier",
            "LightGBM Classifier",
            "SVM (SVC)",
            "K-Nearest Neighbours (KNN)",
            "Naive Bayes",
            "── Regression ──",
            "Linear Regression",
            "Ridge Regression",
            "Lasso Regression",
            "Decision Tree Regressor",
            "Random Forest Regressor",
            "Gradient Boosting Regressor",
            "XGBoost Regressor",
            "LightGBM Regressor",
            "SVR",
            "── Clustering ──",
            "K-Means Clustering",
            "DBSCAN",
            "Agglomerative Clustering",
            "PCA + K-Means Clustering",
            "── Time Series ──",
            "ARIMA",
            "Prophet",
            "Exponential Smoothing",
            "── NLP ──",
            "TF-IDF + Logistic Regression",
            "Topic Modelling (LDA)",
        ]
        # Separate headers from selectable options
        selectable = [t for t in ML_TECHNIQUES if not t.startswith("──")]
        headers    = [t for t in ML_TECHNIQUES if t.startswith("──")]

        st.markdown("**ML technique** (optional)")
        tech_mode = st.radio("", ["Pick from list", "Type manually"],
                             horizontal=True, label_visibility="collapsed",
                             key="tech_mode")

        if tech_mode == "Pick from list":
            # Show full list including headers as disabled-looking separators
            selected = st.selectbox(
                "Choose technique",
                options=["Auto (let system decide)"] + ML_TECHNIQUES,
                label_visibility="collapsed",
                key="tech_select",
            )
            # If user picked a header separator, treat as auto
            ut = "" if selected in (["Auto (let system decide)"] + headers) else selected
            if ut:
                st.caption(f"Selected: `{ut}`")
        else:
            ut = st.text_input(
                "Type technique name",
                placeholder="e.g. XGBoost, Random Forest, ARIMA…",
                label_visibility="collapsed",
                key="tech_text",
            )
    if st.button("Run profiler",type="primary",use_container_width=True):
        with st.spinner("Profiling…"):
            profile,rec=pa.run(df,target_col=target_col or None,
                                user_technique=ut or None)
            st.session_state.profile=profile; st.session_state.rec=rec
    if st.session_state.profile:
        p=st.session_state.profile; rec=st.session_state.rec; st.divider()
        m1,m2,m3,m4,m5=st.columns(5)
        m1.metric("Rows",f"{p.row_count:,}"); m2.metric("Columns",p.col_count)
        m3.metric("Missing",f"{p.overall_null_pct:.1f}%")
        m4.metric("Duplicates",f"{p.duplicate_pct:.1f}%")
        q=p.quality_score
        m5.metric("Quality",f"{'🟢' if q>=80 else '🟡' if q>=60 else '🔴'} {q}/100")
        st.divider(); st.subheader("ML recommendation")
        rc,ac=st.columns([3,2])
        with rc:
            st.success(f"**Recommended:** {rec.primary}")
            st.caption(f"Library: `{rec.primary_lib}`")
            st.markdown(f"**Why:** {rec.reasoning}")
            if rec.task_type: st.caption(f"Task: **{rec.task_type}**")
        with ac:
            if rec.alternatives:
                st.markdown("**Alternatives:**")
                for a in rec.alternatives: st.markdown(f"- {a}")
            if rec.metrics:
                st.markdown("**Metrics:** "+" ".join(f"`{m}`" for m in rec.metrics))
        for w in rec.warnings: st.warning(w)
        if rec.preprocessing:
            with st.expander("Preprocessing steps"):
                for i,s in enumerate(rec.preprocessing,1): st.markdown(f"{i}. {s}")
        if p.quality_issues:
            with st.expander(f"Quality issues ({len(p.quality_issues)})"):
                for issue in p.quality_issues: st.warning(issue)
        st.divider()
        tab1,tab2,tab3,tab4,tab5,tab6=st.tabs(
            ["All columns","Numeric","Categorical","Target","Correlations","Time series"])
        with tab1:
            st.dataframe(pd.DataFrame([{"Column":c.name,"Kind":c.kind,"Type":c.dtype,
                "Nulls %":f"{c.null_pct:.1f}%","Unique":c.unique_count,
                "Outliers":"YES" if c.has_outliers else "no",
                "Constant":"YES" if c.is_constant else "no"} for c in p.columns]),
                use_container_width=True)
        with tab2:
            nc=[c for c in p.columns if c.kind=="numeric"]
            if nc:
                num_rows=[]
                for c in nc:
                    num_rows.append({
                        "Column":   c.name,
                        "Mean":     round(c.mean,4)     if c.mean     is not None else None,
                        "Std":      round(c.std,4)      if c.std      is not None else None,
                        "Min":      round(c.min,4)      if c.min      is not None else None,
                        "Median":   round(c.median,4)   if c.median   is not None else None,
                        "Max":      round(c.max,4)      if c.max      is not None else None,
                        "Skewness": round(c.skewness,4) if c.skewness is not None else None,
                        "Nulls %":  f"{c.null_pct:.1f}%",
                        "Outliers": "⚠️" if c.has_outliers else "—",
                    })
                st.dataframe(pd.DataFrame(num_rows), use_container_width=True)
            else:
                st.info("No numeric columns.")
        with tab3:
            cc=[c for c in p.columns if c.kind in("categorical","boolean")]
            if cc:
                for c in cc:
                    if c.top_values:
                        with st.expander(f"{c.name} — {c.unique_count} unique"):
                            tv=pd.DataFrame(c.top_values,columns=["Value","Count"])
                            tv["Pct"]=(tv["Count"]/p.row_count*100).round(1).astype(str)+"%"
                            st.dataframe(tv,use_container_width=True)
            else: st.info("No categorical columns.")
        with tab4:
            if p.target_col:
                a,b,cc2=st.columns(3)
                a.metric("Target",p.target_col)
                b.metric("Task",p.target_kind or "unknown")
                cc2.metric("Classes",p.target_classes or "—")
                if p.is_imbalanced: st.warning("Class imbalance detected.")
                if p.class_balance:
                    st.dataframe(pd.DataFrame(list(p.class_balance.items()),
                        columns=["Class","Pct %"]),use_container_width=True)
            else: st.info("No target column — unsupervised.")
        with tab5:
            if p.high_correlations:
                dc=pd.DataFrame(p.high_correlations)
                dc.columns=["Feature A","Feature B","r"]
                st.dataframe(dc,use_container_width=True)
                st.caption("r > 0.85 — consider dropping one feature from each pair.")
            else: st.success("No high correlations (r < 0.85).")
        with tab6:
            if p.has_time_series:
                st.success(f"Time series detected — **{p.time_col}**")
                for c in p.columns:
                    if c.name==p.time_col:
                        a,b,cc3=st.columns(3)
                        a.metric("Start",c.date_min or "—")
                        b.metric("End",c.date_max or "—")
                        cc3.metric("Range",f"{c.date_range_days} days" if c.date_range_days else "—")
            else: st.info("No datetime columns detected.")
        st.divider()
        if st.button("Train model →",type="primary",use_container_width=True):
            st.session_state.active_page="ML Engine"; st.rerun()

# ═══════════════════════════════════════════════════════════════
# PAGE 3 — ML ENGINE
# ═══════════════════════════════════════════════════════════════
elif page == "ML Engine":
    st.title("ML Engine")
    st.markdown("Train, evaluate, and explain your ML model.")

    if not st.session_state.result or not st.session_state.result.success:
        st.warning("No data loaded. Go to **Ingest** first."); st.stop()
    if not st.session_state.profile or not st.session_state.rec:
        st.warning("Run the **Profiler** first."); st.stop()

    df  = st.session_state.result.df
    p   = st.session_state.profile
    rec = st.session_state.rec

    # ── Config ────────────────────────────────────────────────
    st.subheader("Training configuration")

    ML_TECHNIQUES_ENGINE = [
        "── Classification ──",
        "Logistic Regression","Decision Tree","Random Forest Classifier",
        "Gradient Boosting Classifier","XGBoost Classifier","LightGBM Classifier",
        "SVM (SVC)","K-Nearest Neighbours (KNN)","Naive Bayes",
        "── Regression ──",
        "Linear Regression","Ridge Regression","Lasso Regression",
        "Decision Tree Regressor","Random Forest Regressor",
        "Gradient Boosting Regressor","XGBoost Regressor","LightGBM Regressor","SVR",
        "── Clustering ──",
        "K-Means Clustering","DBSCAN","Agglomerative Clustering","PCA + K-Means Clustering",
        "── Time Series ──",
        "ARIMA","Prophet","Exponential Smoothing",
        "── NLP ──",
        "TF-IDF + Logistic Regression","Topic Modelling (LDA)",
    ]
    headers_e = [t for t in ML_TECHNIQUES_ENGINE if t.startswith("──")]

    c1,c2,c3 = st.columns(3)
    with c1:
        engine_mode = st.radio("Technique input", ["Pick from list","Type manually"],
                               horizontal=True, key="engine_mode")
        if engine_mode == "Pick from list":
            # Pre-select the recommended technique if it exists in list
            selectable_e = [t for t in ML_TECHNIQUES_ENGINE if not t.startswith("──")]
            default_idx  = 0
            options_e    = ML_TECHNIQUES_ENGINE
            # Find recommended in list (case-insensitive)
            for i,t in enumerate(options_e):
                if rec.primary.lower() in t.lower() or t.lower() in rec.primary.lower():
                    default_idx = i; break
            sel_e = st.selectbox("Choose technique", options_e,
                                  index=default_idx, label_visibility="collapsed",
                                  key="engine_select")
            technique = rec.primary if sel_e in headers_e else sel_e
        else:
            technique = st.text_input("Type technique", value=rec.primary,
                                       label_visibility="collapsed", key="engine_text")
        st.caption(f"Using: `{technique}`")
    with c2:
        test_size = st.slider("Test split %", 10, 40, 20) / 100
        scale     = st.toggle("Scale features", value=True)
    with c3:
        run_cv = st.toggle("Cross-validation", value=True)
        is_cluster = any(k in technique.lower() for k in
                         ("cluster","kmeans","k-means","dbscan","agglomerative"))
        n_clusters = st.number_input("Clusters", 2, 20, 3) if is_cluster else 3

    if st.button("🚀 Train model", type="primary", use_container_width=True):
        with st.spinner(f"Training {technique}…"):
            ml_result = engine.run(
                df, p, rec,
                override_technique=technique,
                n_clusters=n_clusters,
                test_size=test_size,
                run_cv=run_cv,
                scale_features=scale,
            )
            st.session_state.ml_result = ml_result

    # ── Results ───────────────────────────────────────────────
    if st.session_state.ml_result:
        mr = st.session_state.ml_result
        st.divider()

        if not mr.success:
            st.error(f"Training failed: {mr.error}")
            st.stop()

        for w in mr.warnings: st.warning(w)
        tr = mr.training
        pr = mr.prep

        # Metrics row
        st.subheader("Results")
        if mr.task_type == "classification":
            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Accuracy",  f"{tr.accuracy:.1%}"  if tr.accuracy  else "—")
            m2.metric("F1 Score",  f"{tr.f1:.4f}"        if tr.f1        else "—")
            m3.metric("Precision", f"{tr.precision:.4f}" if tr.precision else "—")
            m4.metric("Recall",    f"{tr.recall:.4f}"    if tr.recall    else "—")
            m5.metric("AUC-ROC",   f"{tr.auc_roc:.4f}"  if tr.auc_roc   else "—")
            if tr.cv_mean is not None:
                st.info(f"Cross-validation F1: **{tr.cv_mean:.4f}** ± {tr.cv_std:.4f}  |  Train time: {tr.train_time_sec}s")

        elif mr.task_type == "regression":
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("R²",   f"{tr.r2:.4f}"    if tr.r2   is not None else "—")
            m2.metric("RMSE", f"{tr.rmse:.4f}"  if tr.rmse is not None else "—")
            m3.metric("MAE",  f"{tr.mae:.4f}"   if tr.mae  is not None else "—")
            m4.metric("MAPE", f"{tr.mape:.2f}%" if tr.mape is not None else "—")
            if tr.cv_mean is not None:
                st.info(f"Cross-validation R²: **{tr.cv_mean:.4f}** ± {tr.cv_std:.4f}  |  Train time: {tr.train_time_sec}s")

        else:  # clustering
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Clusters found",   tr.n_clusters_found or "—")
            m2.metric("Silhouette score", f"{tr.silhouette:.4f}"    if tr.silhouette    else "—")
            m3.metric("Davies-Bouldin",   f"{tr.davies_bouldin:.4f}" if tr.davies_bouldin else "—")
            m4.metric("Train time",       f"{tr.train_time_sec}s")

        # ── Detail tabs ───────────────────────────────────────
        st.divider()
        if mr.task_type == "classification":
            tab1,tab2,tab3,tab4 = st.tabs(
                ["Feature importance","Confusion matrix","Classification report","Predictions"])
            with tab1:
                if tr.feature_importance is not None:
                    fi_show = tr.feature_importance.head(20).copy()
                    fi_show["importance"]     = fi_show["importance"].round(6)
                    fi_show["importance_pct"] = fi_show["importance_pct"].round(2)
                    st.dataframe(fi_show.reset_index(drop=True), use_container_width=True)
                    st.caption("Top 20 features — higher importance = more influence on predictions.")
                else:
                    st.info("Feature importance not available for this model.")
            with tab2:
                if tr.confusion_mat is not None:
                    labels = pr.class_names if pr.class_names else [str(i) for i in range(len(tr.confusion_mat))]
                    cm_df = pd.DataFrame(
                        tr.confusion_mat,
                        index=[f"Actual {l}" for l in labels],
                        columns=[f"Pred {l}" for l in labels],
                    )
                    st.dataframe(cm_df, use_container_width=True)
                    st.caption("Diagonal = correct predictions.")
            with tab3:
                if tr.class_report:
                    st.code(tr.class_report, language=None)
            with tab4:
                if tr.y_pred is not None:
                    inv = pr.label_encoder.inverse_transform if pr.label_encoder else lambda x: x
                    pred_df = pd.DataFrame({
                        "Actual":    inv(pr.y_test.astype(int)),
                        "Predicted": inv(tr.y_pred.astype(int)),
                        "Correct":   (pr.y_test == tr.y_pred).astype(str),
                    }).head(100)
                    st.dataframe(pred_df, use_container_width=True)

        elif mr.task_type == "regression":
            tab1,tab2,tab3 = st.tabs(["Feature importance","Predictions","Residuals"])
            with tab1:
                if tr.feature_importance is not None:
                    st.dataframe(tr.feature_importance.head(20), use_container_width=True)
                else: st.info("Feature importance not available for this model.")
            with tab2:
                if tr.y_pred is not None:
                    st.dataframe(pd.DataFrame({
                        "Actual":    pr.y_test.round(2),
                        "Predicted": tr.y_pred.round(2),
                        "Error":     (pr.y_test - tr.y_pred).round(2),
                        "Abs Error": np.abs(pr.y_test - tr.y_pred).round(2),
                    }).head(100), use_container_width=True)
            with tab3:
                if tr.y_pred is not None:
                    res = pd.DataFrame({"Residual": pr.y_test - tr.y_pred})
                    st.dataframe(res.describe().T.round(4), use_container_width=True)
                    st.caption("Good models have residuals centred near 0.")

        else:  # clustering
            tab1,tab2 = st.tabs(["Cluster distribution","Raw labels"])
            with tab1:
                if tr.cluster_labels is not None:
                    u, c = np.unique(tr.cluster_labels, return_counts=True)
                    st.dataframe(pd.DataFrame({
                        "Cluster": [f"Cluster {l}" if l>=0 else "Noise" for l in u],
                        "Count": c,
                        "Pct %": (c / c.sum() * 100).round(1),
                    }), use_container_width=True)
            with tab2:
                if tr.cluster_labels is not None:
                    st.dataframe(pd.DataFrame({"cluster": tr.cluster_labels}).head(100),
                                 use_container_width=True)

        # ── Download ──────────────────────────────────────────
        st.divider()
        if tr.y_pred is not None or tr.cluster_labels is not None:
            if mr.task_type == "classification" and tr.y_pred is not None:
                inv = pr.label_encoder.inverse_transform if pr.label_encoder else lambda x: x
                out = pd.DataFrame({"actual": inv(pr.y_test.astype(int)),
                                    "predicted": inv(tr.y_pred.astype(int))})
            elif mr.task_type == "regression" and tr.y_pred is not None:
                out = pd.DataFrame({"actual": pr.y_test, "predicted": tr.y_pred,
                                    "error": pr.y_test - tr.y_pred})
            else:
                out = pd.DataFrame({"cluster": tr.cluster_labels})
            st.download_button("Download predictions as CSV",
                out.to_csv(index=False).encode(), "predictions.csv", "text/csv")

# ═══════════════════════════════════════════════════════════════
# PAGE 4 — SPECIALIST AGENTS
# ═══════════════════════════════════════════════════════════════
elif page == "Specialist Agents":
    st.title("Specialist Agents")
    st.markdown("AI-powered agents that work on your data using natural language.")

    if not st.session_state.result or not st.session_state.result.success:
        st.warning("No data loaded. Go to **Ingest** first."); st.stop()

    df = st.session_state.result.df

    # ── API Key input ─────────────────────────────────────────
    with st.expander("🔑 Anthropic API Key (required for AI features)", expanded=not st.session_state.api_key):
        api_key_input = st.text_input(
            "Enter your Anthropic API key",
            value=st.session_state.api_key,
            type="password",
            placeholder="sk-ant-...",
            help="Get your key at console.anthropic.com. Without it, agents run in demo mode."
        )
        if api_key_input != st.session_state.api_key:
            st.session_state.api_key = api_key_input
        if st.session_state.api_key:
            st.success("API key set — full AI mode enabled.")
        else:
            st.info("No API key — agents run in demo mode with limited capability.")

    api_key = st.session_state.api_key
    st.divider()

    # ── Agent tabs ────────────────────────────────────────────
    tab_sql, tab_clean, tab_code, tab_insight = st.tabs([
        "SQL Agent", "Cleaning Agent", "Code Agent", "Insight Agent"
    ])

    # ── SQL AGENT ─────────────────────────────────────────────
    with tab_sql:
        st.subheader("SQL Agent")
        st.markdown("Ask questions in plain English — get SQL + results automatically.")

        col_q, col_t = st.columns([4, 1])
        question = col_q.text_input(
            "Ask a question about your data",
            placeholder="e.g. What is the average income by department?",
            key="sql_question"
        )
        table_name = col_t.text_input("Table name", value="data", key="sql_table")

        # Suggested queries
        with st.expander("Need inspiration? Try these examples"):
            examples = [
                "What are the top 10 rows by the highest numeric value?",
                "How many records are in each category?",
                "What is the average of each numeric column?",
                "Show all rows where any value is missing",
                "What is the maximum and minimum of each numeric column?",
            ]
            for ex in examples:
                if st.button(ex, key=f"ex_{ex[:20]}"):
                    st.session_state["sql_prefill"] = ex
                    st.rerun()

        # Use prefilled question if set
        if "sql_prefill" in st.session_state and st.session_state["sql_prefill"]:
            question = st.session_state["sql_prefill"]

        if st.button("Run SQL Agent", type="primary", use_container_width=True, key="run_sql"):
            if not question:
                st.error("Please enter a question.")
            else:
                st.session_state["sql_prefill"] = ""
                with st.spinner("Generating and running SQL…"):
                    agent  = SQLAgent(api_key=api_key)
                    result = agent.run(df, question, table=table_name)
                    st.session_state.sql_result = result

        if st.session_state.sql_result:
            r = st.session_state.sql_result
            st.divider()
            if not r.success:
                st.error(f"SQL Agent failed: {r.error}")
            else:
                # Show SQL
                if r.code:
                    st.markdown("**Generated SQL:**")
                    st.code(r.code, language="sql")
                # Show explanation
                if r.output:
                    st.markdown("**Explanation:**")
                    st.info(r.output)
                # Show result table
                if r.data is not None and isinstance(r.data, pd.DataFrame):
                    st.markdown(f"**Result** — {len(r.data):,} rows × {len(r.data.columns)} columns")
                    st.dataframe(r.data.head(200), use_container_width=True)
                    st.download_button("Download result CSV",
                        r.data.to_csv(index=False).encode(),
                        "sql_result.csv", "text/csv")
                # Steps
                with st.expander("Agent steps"):
                    for s in r.steps: st.caption(s)

    # ── CLEANING AGENT ────────────────────────────────────────
    with tab_clean:
        st.subheader("Data Cleaning Agent")
        st.markdown("Automatically detects and fixes data quality issues.")

        c1, c2 = st.columns(2)
        with c1:
            target_for_clean = st.selectbox(
                "Target column (will not be dropped)",
                ["None"] + list(df.columns), key="clean_target"
            )
            target_for_clean = None if target_for_clean == "None" else target_for_clean
        with c2:
            aggressive = st.toggle("Aggressive mode", value=False,
                help="Drops more rows with nulls. Use with caution.")

        # Show current issues
        null_counts = df.isna().sum()
        null_cols   = null_counts[null_counts > 0]
        dup_count   = df.duplicated().sum()
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Duplicate rows", f"{dup_count:,}")
        col_b.metric("Columns with nulls", len(null_cols))
        col_c.metric("Total null cells", f"{null_counts.sum():,}")

        if st.button("Run Cleaning Agent", type="primary", use_container_width=True, key="run_clean"):
            with st.spinner("Analysing and cleaning data…"):
                agent  = CleaningAgent(api_key=api_key)
                result = agent.run(df, aggressive=aggressive, target_col=target_for_clean)
                st.session_state.clean_result = result

        if st.session_state.clean_result:
            r = st.session_state.clean_result
            st.divider()
            if not r.success:
                st.error(f"Cleaning failed: {r.error}")
            else:
                for w in r.warnings: st.warning(w)
                if r.output:
                    st.markdown("**Cleaning report:**")
                    st.markdown(r.output)
                if r.data is not None:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Original rows", f"{len(df):,}")
                    m2.metric("Clean rows",    f"{len(r.data):,}")
                    m3.metric("Rows removed",  f"{len(df)-len(r.data):,}")
                    st.dataframe(r.data.head(50), use_container_width=True)
                    col_dl1, col_dl2 = st.columns(2)
                    col_dl1.download_button("Download clean data",
                        r.data.to_csv(index=False).encode(),
                        "clean_data.csv", "text/csv")
                    if col_dl2.button("Use this as active dataset"):
                        from ingestion import IngestionResult
                        new_result = IngestionResult(
                            success=True, df=r.data,
                            source="Cleaned data",
                        )
                        st.session_state.result = new_result
                        st.success("Active dataset updated to cleaned version!")
                        st.rerun()

    # ── CODE AGENT ────────────────────────────────────────────
    with tab_code:
        st.subheader("Code Agent")
        st.markdown("Describe an analysis in plain English — get Python code + results.")

        request = st.text_area(
            "What analysis do you want to run?",
            placeholder="e.g. Calculate the correlation between income and loan amount\ne.g. Find the top 10 customers by spending\ne.g. Show the distribution of the target variable",
            height=100,
            key="code_request"
        )

        with st.expander("Example requests"):
            code_examples = [
                "Calculate the correlation between all numeric columns",
                "Show summary statistics for each column",
                "Count missing values per column",
                "Find the top 5 most common values in each categorical column",
                "Calculate the percentage distribution of the target variable",
            ]
            for ex in code_examples:
                if st.button(ex, key=f"cex_{ex[:20]}"):
                    st.session_state["code_prefill"] = ex
                    st.rerun()

        # Use prefilled request if set
        if "code_prefill" in st.session_state and st.session_state["code_prefill"]:
            request = st.session_state["code_prefill"]

        if st.button("Run Code Agent", type="primary", use_container_width=True, key="run_code"):
            if not request:
                st.error("Please describe the analysis.")
            else:
                st.session_state["code_prefill"] = ""
                with st.spinner("Writing and running Python code…"):
                    agent  = CodeAgent(api_key=api_key)
                    result = agent.run(df, request)
                    st.session_state.code_result = result

        if st.session_state.code_result:
            r = st.session_state.code_result
            st.divider()
            if not r.success:
                st.error(f"Code Agent failed: {r.error}")
            else:
                for w in r.warnings: st.warning(w)
                if r.code:
                    st.markdown("**Generated code:**")
                    st.code(r.code, language="python")
                if r.output:
                    st.markdown("**Explanation:**")
                    st.info(r.output)
                if r.data is not None:
                    st.markdown("**Result:**")
                    if isinstance(r.data, pd.DataFrame):
                        st.dataframe(r.data, use_container_width=True)
                        st.download_button("Download result",
                            r.data.to_csv(index=False).encode(),
                            "code_result.csv", "text/csv")
                    elif isinstance(r.data, dict):
                        st.json(r.data)
                    else:
                        st.write(r.data)

    # ── INSIGHT AGENT ─────────────────────────────────────────
    with tab_insight:
        st.subheader("Insight Agent")
        st.markdown("Get plain-English explanations of your ML results and data.")

        insight_mode = st.radio(
            "What would you like to understand?",
            ["Explain ML results", "Answer a question about the data"],
            horizontal=True, key="insight_mode"
        )

        if insight_mode == "Explain ML results":
            if not st.session_state.ml_result or not st.session_state.ml_result.success:
                st.warning("No ML results yet. Run the **ML Engine** first.")
            else:
                mr  = st.session_state.ml_result
                tr  = mr.training
                pr  = mr.prep

                # Build metrics dict
                if mr.task_type == "classification":
                    metrics = {"accuracy": tr.accuracy, "f1_score": tr.f1,
                               "precision": tr.precision, "recall": tr.recall,
                               "auc_roc": tr.auc_roc}
                elif mr.task_type == "regression":
                    metrics = {"r2": tr.r2, "rmse": tr.rmse,
                               "mae": tr.mae, "mape": tr.mape}
                else:
                    metrics = {"silhouette": tr.silhouette,
                               "davies_bouldin": tr.davies_bouldin,
                               "n_clusters": tr.n_clusters_found}

                metrics = {k:v for k,v in metrics.items() if v is not None}

                st.markdown(f"**Model:** `{mr.technique}` | **Task:** {mr.task_type}")
                if st.button("Generate insight report", type="primary",
                             use_container_width=True, key="run_insight"):
                    with st.spinner("Generating insights…"):
                        agent  = InsightAgent(api_key=api_key)
                        result = agent.summarise_ml(
                            technique   = mr.technique,
                            metrics     = metrics,
                            task_type   = mr.task_type,
                            target      = pr.target_name if pr else "target",
                            feature_imp = tr.feature_importance,
                            n_train     = len(pr.X_train) if pr else 0,
                            n_test      = len(pr.X_test)  if pr else 0,
                            class_names = pr.class_names  if pr else None,
                        )
                        st.session_state.insight_result = result

        else:  # Answer a question
            user_q = st.text_area(
                "What would you like to know?",
                placeholder="e.g. Which features are most important for predicting churn?\ne.g. Is this a balanced dataset?\ne.g. What does a high F1 score mean for this problem?",
                height=100, key="insight_question"
            )

            context = ""
            if st.session_state.ml_result and st.session_state.ml_result.success:
                mr = st.session_state.ml_result
                context = f"ML model: {mr.technique}, task: {mr.task_type}"
                if mr.training.accuracy: context += f", accuracy: {mr.training.accuracy}"
                if mr.training.r2:       context += f", R2: {mr.training.r2}"

            if st.button("Ask", type="primary", use_container_width=True, key="run_qa"):
                if not user_q:
                    st.error("Please enter a question.")
                else:
                    with st.spinner("Thinking…"):
                        agent  = InsightAgent(api_key=api_key)
                        result = agent.answer_question(user_q, df=df, context=context)
                        st.session_state.insight_result = result

        if st.session_state.insight_result:
            r = st.session_state.insight_result
            st.divider()
            if not r.success:
                st.error(f"Insight Agent failed: {r.error}")
            else:
                st.markdown(r.output)

# ═══════════════════════════════════════════════════════════════
# PAGE 5 — AI ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════
elif page == "AI Orchestrator":
    st.title("AI Orchestrator")
    st.markdown(
        "Describe your analysis goal in plain English. "
        "The orchestrator plans and runs all agents automatically."
    )

    if not st.session_state.result or not st.session_state.result.success:
        st.warning("No data loaded. Go to **Ingest** first."); st.stop()

    df      = st.session_state.result.df
    api_key = st.session_state.get("api_key", "")

    # ── API key reminder ──────────────────────────────────────
    if not api_key:
        st.info(
            "No API key set — orchestrator runs in demo mode. "
            "Set your key on the **Specialist Agents** page for full AI planning."
        )

    # ── Goal input ────────────────────────────────────────────
    st.subheader("What do you want to analyse?")

    GOAL_EXAMPLES = [
        "Analyse customer churn and find what drives it",
        "Predict loan defaults and identify the highest risk customers",
        "Segment customers by behaviour and find key patterns",
        "Find correlations between all features and the target variable",
        "Clean the data, profile it, and give me a full summary",
        "Detect anomalies and outliers in this dataset",
    ]

    col_g, col_e = st.columns([3, 1])
    with col_e:
        if st.button("Random example", use_container_width=True):
            import random
            st.session_state["orch_goal_prefill"] = random.choice(GOAL_EXAMPLES)
            st.rerun()

    prefill = st.session_state.get("orch_goal_prefill", "")
    goal = col_g.text_input(
        "Analysis goal",
        value=prefill,
        placeholder="e.g. Analyse customer churn and find what drives it",
        key="orch_goal",
        label_visibility="collapsed",
    )

    with st.expander("Example goals"):
        for ex in GOAL_EXAMPLES:
            if st.button(ex, key=f"og_{ex[:25]}"):
                st.session_state["orch_goal_prefill"] = ex
                st.rerun()

    st.divider()

    # ── Plan first, run second ─────────────────────────────────
    col_plan, col_run = st.columns(2)

    with col_plan:
        if st.button("📋 Generate plan", use_container_width=True):
            if not goal:
                st.error("Enter a goal first.")
            else:
                with st.spinner("Planning…"):
                    orch = Orchestrator(api_key=api_key)
                    plan = orch.plan(goal, df)
                    st.session_state.orch_plan   = plan
                    st.session_state.orch_report = None

    with col_run:
        if st.button("🚀 Run full analysis", type="primary", use_container_width=True):
            if not goal:
                st.error("Enter a goal first.")
            else:
                plan = st.session_state.get("orch_plan")
                if not plan or plan.goal != goal:
                    orch_temp = Orchestrator(api_key=api_key)
                    plan = orch_temp.plan(goal, df)
                    st.session_state.orch_plan = plan

                # Live progress
                progress_bar = st.progress(0)
                status_text  = st.empty()
                n_steps      = len(plan.tasks)

                def on_step(step, agent, status):
                    pct = int((step - 1) / n_steps * 100)
                    if status == "done":   pct = int(step / n_steps * 100)
                    progress_bar.progress(min(pct, 100))
                    icons = {"running":"⏳","done":"✅","failed":"❌"}
                    status_text.markdown(
                        f"**Step {step}/{n_steps}** — `{agent}` agent {icons.get(status,'')} {status}"
                    )

                with st.spinner("Running orchestrated analysis…"):
                    orch   = Orchestrator(api_key=api_key)
                    report = orch.run(goal, df, on_step=on_step,
                                     existing_plan=plan)
                    st.session_state.orch_report = report
                    st.session_state.orch_plan   = plan

                progress_bar.progress(100)
                status_text.markdown("**Analysis complete!** ✅")

    # ── Show plan ─────────────────────────────────────────────
    if st.session_state.orch_plan and not st.session_state.orch_report:
        plan = st.session_state.orch_plan
        st.divider()
        st.subheader("Execution plan")
        st.caption(f"Goal: {plan.goal}")

        AGENT_ICONS = {
            "cleaning": "🧹", "profiler": "🔍", "ml": "🤖",
            "sql": "🗄️",  "code": "🐍", "insight": "💡",
        }
        AGENT_DESC = {
            "cleaning": "Fix data quality issues",
            "profiler": "Profile data and detect ML task",
            "ml":       "Train and evaluate ML model",
            "sql":      "Run SQL analysis query",
            "code":     "Run Python analysis code",
            "insight":  "Generate plain-English insights",
        }
        for task in plan.tasks:
            icon = AGENT_ICONS.get(task.agent, "⚙️")
            with st.container():
                c1, c2 = st.columns([1, 6])
                c1.markdown(f"### {icon}")
                c2.markdown(f"**Step {task.step} — {task.agent.title()} Agent**")
                c2.caption(task.task)
            if task.step < len(plan.tasks):
                st.markdown("↓")

        st.divider()
        st.markdown("Happy with this plan? Click **🚀 Run full analysis** to execute it.")

    # ── Show results ──────────────────────────────────────────
    if st.session_state.orch_report:
        report = st.session_state.orch_report
        plan   = st.session_state.orch_plan
        st.divider()

        # Summary bar
        n_ok   = sum(1 for s in report.steps if s.success)
        n_fail = len(report.steps) - n_ok
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Steps completed", f"{n_ok}/{len(report.steps)}")
        m2.metric("Failed steps",    n_fail)
        m3.metric("Total time",      f"{report.total_sec}s")
        m4.metric("Status", "✅ Success" if report.success else "⚠️ Partial")

        # Final insight
        if report.final_insight:
            st.divider()
            st.subheader("Analysis report")
            st.markdown(report.final_insight)

        # Step-by-step details
        st.divider()
        st.subheader("Step details")
        for s in report.steps:
            icon = "✅" if s.success else "❌"
            agent_icon = {"cleaning":"🧹","profiler":"🔍","ml":"🤖",
                          "sql":"🗄️","code":"🐍","insight":"💡"}.get(s.agent,"⚙️")
            with st.expander(
                f"{icon} {agent_icon} Step {s.step} — {s.agent.title()} Agent  "
                f"({s.duration_sec}s)"
            ):
                if not s.success:
                    st.error(f"Error: {s.error}")
                else:
                    if s.output:
                        st.markdown(s.output)
                    if s.code:
                        st.code(s.code,
                                language="sql" if s.agent=="sql" else "python")
                    if s.data is not None and isinstance(s.data, pd.DataFrame):
                        st.dataframe(s.data.head(50), use_container_width=True)
                    if s.warnings:
                        for w in s.warnings: st.warning(w)

        # Downloads
        st.divider()
        dl1, dl2 = st.columns(2)
        if report.clean_df is not None:
            dl1.download_button(
                "Download clean dataset",
                report.clean_df.to_csv(index=False).encode(),
                "clean_data.csv", "text/csv",
            )
        if report.result_df is not None:
            dl2.download_button(
                "Download analysis results",
                report.result_df.to_csv(index=False).encode(),
                "analysis_results.csv", "text/csv",
            )
        if report.final_insight:
            st.download_button(
                "Download insight report as text",
                report.final_insight.encode(),
                "insight_report.txt", "text/plain",
                use_container_width=True,
            )

# ═══════════════════════════════════════════════════════════════
# PAGE 6 — OUTPUT LAYER
# ═══════════════════════════════════════════════════════════════
elif page == "Output Layer":
    st.title("Output Layer")
    st.markdown(
        "Generate charts, download reports, and export all results "
        "as a single self-contained HTML file."
    )

    if not st.session_state.result or not st.session_state.result.success:
        st.warning("No data loaded. Go to **Ingest** first."); st.stop()

    df         = st.session_state.result.df
    profile    = st.session_state.get("profile")
    ml_result  = st.session_state.get("ml_result")
    orch_report = st.session_state.get("orch_report")

    # Use orchestrator insight if available
    insight_text = ""
    if orch_report and orch_report.final_insight:
        insight_text = orch_report.final_insight
    elif st.session_state.get("insight_result") and st.session_state.insight_result.output:
        insight_text = st.session_state.insight_result.output

    source_name = st.session_state.result.source
    goal = ""
    if orch_report:
        goal = orch_report.goal
    elif profile and profile.target_col:
        goal = f"Analysis of '{profile.target_col}'"
    else:
        goal = "Data Analysis Report"

    # ── Generate button ───────────────────────────────────────
    st.subheader("Report configuration")
    col_g, col_s = st.columns(2)
    report_title = col_g.text_input("Report title", value=goal)
    source_label = col_s.text_input("Data source label", value=source_name[:60])

    include_charts  = st.toggle("Include charts",          value=True)
    include_ml      = st.toggle("Include ML results",      value=bool(ml_result))
    include_insight = st.toggle("Include insight report",  value=bool(insight_text))
    include_sample  = st.toggle("Include data sample",     value=True)

    if st.button("⚙️ Generate all outputs", type="primary", use_container_width=True):
        with st.spinner("Generating charts and report…"):
            mgr    = ExportManager()
            bundle = mgr.generate(
                df           = df,
                goal         = report_title,
                profile      = profile if include_ml else None,
                ml_result    = ml_result if include_ml else None,
                insight_text = insight_text if include_insight else "",
                source_name  = source_label,
            )
            st.session_state["export_bundle"] = bundle

    # ── Results ───────────────────────────────────────────────
    if "export_bundle" in st.session_state and st.session_state.export_bundle:
        bundle = st.session_state.export_bundle

        if bundle.errors:
            for e in bundle.errors: st.warning(f"Warning: {e}")

        st.divider()
        st.subheader("Downloads")

        # HTML report — most prominent
        if bundle.html_report:
            st.download_button(
                "📄 Download full HTML report",
                bundle.html_report.encode(),
                file_name="analysis_report.html",
                mime="text/html",
                use_container_width=True,
                type="primary",
            )
            st.caption("Opens in any browser. Contains all charts, metrics, and insights — no internet needed.")

        st.divider()
        col1, col2, col3 = st.columns(3)

        if bundle.csv_clean:
            col1.download_button(
                "📊 Clean dataset (CSV)",
                bundle.csv_clean,
                "clean_data.csv", "text/csv",
                use_container_width=True,
            )
        if bundle.csv_predictions:
            col2.download_button(
                "🎯 Predictions (CSV)",
                bundle.csv_predictions,
                "predictions.csv", "text/csv",
                use_container_width=True,
            )
        if insight_text:
            col3.download_button(
                "💡 Insight report (TXT)",
                insight_text.encode(),
                "insight_report.txt", "text/plain",
                use_container_width=True,
            )

        # ── Chart preview ─────────────────────────────────────
        if bundle.charts and include_charts:
            st.divider()
            st.subheader("Chart preview")

            CHART_LABELS = {
                "distribution":      "Feature distributions",
                "correlation":       "Correlation heatmap",
                "missing_values":    "Missing values",
                "feature_importance":"Feature importance",
                "confusion_matrix":  "Confusion matrix",
                "actual_vs_predicted":"Actual vs Predicted",
                "clusters":          "Cluster visualisation",
            }

            for name, img_bytes in bundle.charts.items():
                if img_bytes:
                    label = CHART_LABELS.get(name, name.replace("_"," ").title())
                    with st.expander(f"📊 {label}", expanded=(name == "feature_importance")):
                        st.image(img_bytes, use_container_width=True)
                        st.download_button(
                            f"Download {label} (PNG)",
                            img_bytes,
                            f"{name}.png", "image/png",
                            key=f"dl_chart_{name}",
                        )

        # ── Summary ───────────────────────────────────────────
        st.divider()
        n_charts = sum(1 for v in bundle.charts.values() if v)
        m1, m2, m3 = st.columns(3)
        m1.metric("Charts generated",  n_charts)
        m2.metric("Report size",
                  f"{len(bundle.html_report or '') // 1024} KB")
        m3.metric("Outputs ready",
                  sum([bool(bundle.html_report), bool(bundle.csv_clean),
                       bool(bundle.csv_predictions), bool(insight_text)]))