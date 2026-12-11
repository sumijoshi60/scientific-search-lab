"""Legacy route checks choose their starting model explicitly."""
from streamlit.testing.v1 import AppTest


def baseline_app(*args,**kwargs):
    #The new-session Haiku default is covered by test_haiku_streamlit.
    app=AppTest.from_file(*args,**kwargs)
    app.session_state['trec_model']='Original TF-IDF'
    return app
