"""FloodGuard: entry point and navigation. Run with `streamlit run app.py`."""
import streamlit as st

from src.config import APP_NAME, ASSET_DIR
from src.ui import footer

st.set_page_config(page_title=APP_NAME, page_icon=str(ASSET_DIR / "icon.png"), layout="wide")
st.logo(str(ASSET_DIR / "logo.png"), icon_image=str(ASSET_DIR / "icon.png"), size="large")

page = st.navigation(
    {
        "": [st.Page("app_pages/0_Home.py", title="Home", icon=":material/home:", default=True)],
        "Explore the data": [
            st.Page("app_pages/1_Rainfall_Analysis.py", title="Rainfall Analysis", icon=":material/rainy:"),
            st.Page("app_pages/2_Flood_Risk_Prediction.py", title="Flood Risk Prediction", icon=":material/flood:"),
            st.Page("app_pages/3_Interactive_Risk_Map.py", title="Interactive Risk Map", icon=":material/map:"),
            st.Page("app_pages/6_Area_Comparison.py", title="Area Comparison", icon=":material/compare:"),
            st.Page("app_pages/7_Rainfall_Forecasting.py", title="Rainfall Forecasting", icon=":material/show_chart:"),
        ],
        "Places": [
            st.Page("app_pages/10_Location_Lookup.py", title="Location Lookup", icon=":material/search:"),
            st.Page("app_pages/11_Route_Information.py", title="Route Information", icon=":material/route:"),
        ],
        "Community": [
            st.Page("app_pages/4_Report_Waterlogging.py", title="Report Waterlogging", icon=":material/add_a_photo:"),
            st.Page("app_pages/5_Track_Reports.py", title="Track Reports", icon=":material/fact_check:"),
            st.Page("app_pages/8_Community_Dashboard.py", title="Community Dashboard", icon=":material/monitoring:"),
        ],
        "About": [st.Page("app_pages/9_About.py", title="About FloodGuard", icon=":material/info:")],
    }
)
page.run()
footer()
