Ethiopia Nitrogen & Cereal–Legume Systems Dashboard – v5.2 (validated, clean)

- Unterminated-string issue fixed using a triple-quoted st.info block.
- Includes N balance, cereal–legume rotations, SOC & carbon, profit, national N table,
  Plotly choropleth (requires Ethiopia shapefile/GeoJSON), ML yield, SoilGrids live soil fetch,
  APSIM/DSSAT simulation-driven N recs, and batch CSV tool.

Run with:

pip install -r requirements.txt
streamlit run app.py
