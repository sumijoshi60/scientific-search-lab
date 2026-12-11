# Ettin-68M Streamlit integration

Added separate Ettin-68M and 75% Ettin-68M / 25% BM25 fusion choices. Original TF-IDF remains the initial default. All previous choices and the preserved32M adapter remain unchanged.

Both68M options use the evaluated BM25 top100, PostgreSQL records, pinned68M weights, MPS float32 batch4 and512-token input limit. One worker is loaded lazily and warmed once per worker/assets revision, then shared by the two options. Compare shows standalone/fusion using exactly one neural pass; it does not run32M too. Backend switches remain disabled for these evaluated routes.

Two real Streamlit AppTest tests passed: new68M cases33/8/18 at5/20/10 displayed papers matched frozen IDs/order/scores exactly, including both Compare columns; preparation/worker reuse and one-pass Compare verified, novel/empty/no-match queries checked. The existing32M/baseline UI regression also passed. Live server restarted on http://127.0.0.1:8503 and returned200/health ok.

Only app.py and README.md changed among pre-existing protected files. All697 previously protected source/results paths except these authorized UI/docs changes remain unchanged. Saved68M experiment and model assets preserved. Previous app snapshot: app_before_ettin68.py.
