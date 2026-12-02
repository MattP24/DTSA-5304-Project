#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
import streamlit as st

pio.renderers.default = "notebook"


# In[24]:


df = pd.read_csv("student_ai_usage.csv")


# In[25]:


df.head()


# In[37]:


grouped_df = df.groupby(["Major_Category", "Year_of_Study"], as_index=False)["Weekly_GenAI_Hours"].mean()

fig = px.bar(
    grouped_df,
    x="Major_Category",
    y="Weekly_GenAI_Hours",
    color="Year_of_Study",
)

st.plotly_chart(fig)


# In[ ]:





# In[ ]:




