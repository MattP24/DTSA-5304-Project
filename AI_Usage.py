#!/usr/bin/env python
# coding: utf-8

# # AI Usage & Student Academic Performance Analysis

# ## Introduction
# The data for this analysis was sourced from Kaggle.com and can be found [here](https://www.kaggle.com/datasets/ranaghulamnabi/ai-usage-and-student-academic-performance-analysis).
# The data contains student information, academic performance, student AI usage, and student study habits. The below visualizations are intended to help users explore how AI may influence students academic performce and well-being. Some interesting questions that guided visualization design:
# 1. Is AI usage similar accross different subgroups of the student population?
# 2. Is there a correlation between AI usage and student performance?
# 3. Does AI usage influence measures of student well-being such as anxiety or burnout?

# ## More About the Data
# Below are descriptions of the data presented in the visualizations. These descriptions were taken from the Kaggle page. Additional information about how and when the data was originally sourced is not available.
# 
# - Major_Category — Academic field or major category
# - Year_of_Study — Student academic year
# - Pre_Semester_GPA — GPA before AI usage period
# - Post_Semester_GPA — GPA after semester completion
# - Post_Semester_GPA_Difference - Difference between pre- and post-GPA (not part of original dataset)
# - Skill_Retention_Score — Retained learning and understanding score
# - Weekly_GenAI_Hours — Weekly hours spent using AI tools
# - Prompt_Engineering_Skill — Skill level in writing AI prompts
# - Tool_Diversity — Number of different AI tools used
# - Traditional_Study_Hours — Weekly non-AI study hours
# - Perceived_AI_Dependency — Self-reported dependency on AI tools
# - Anxiety_Level_During_Exams — Student exam anxiety level
# - Burnout_Risk_Level — Burnout risk classification

# In[2]:


import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
import ipywidgets as widgets
import plotly.graph_objects as go
from IPython.display import clear_output, display

pio.renderers.default = "notebook"


# In[3]:


df = pd.read_csv("student_ai_usage.csv", index_col=0)
df['Post_Semester_GPA_Difference'] = df['Post_Semester_GPA'] - df['Pre_Semester_GPA']
df['Burnout_Risk_Level'] = df['Burnout_Risk_Level'].map({'Low': 1, 'Medium': 2, 'High': 3})


# ## Student Subgroups
# View how data may differ across student subgroups. All values are averaged across subgroups.

# In[8]:


x_list = ["Major_Category", "Year_of_Study"]
y_list = ['Weekly_GenAI_Hours', 'Pre_Semester_GPA', 'Post_Semester_GPA', 'Post_Semester_GPA_Difference',
          'Tool_Diversity', 'Traditional_Study_Hours', 'Perceived_AI_Dependency',
          'Anxiety_Level_During_Exams', 'Skill_Retention_Score']

x_dropdown = st.selectbox("X-Axis:", options=x_list, index=x_list.index('Major_Category'))
y_dropdown = st.selectbox("Y-Axis:", options=y_list, index=y_list.index('Weekly_GenAI_Hours'))

prompt_skill_options = list(df['Prompt_Engineering_Skill'].unique())
prompt_skill_filter = st.multiselect("Prompt Engineering Skill", options=prompt_skill_options, default=prompt_skill_options)
options=prompt_skill_options, default=prompt_skill_options)

filtered_df = df[df['Prompt_Engineering_Skill'].isin(prompt_skill_filter)]

if filtered_df.empty:
    st.warning("Please select at least one Prompt Engineering Skill.")
else:
    grouped_df = filtered_df.groupby(x_dropdown, as_index=False)[y_dropdown].mean()
    fig = px.bar(grouped_df, x=x_dropdown, y=y_dropdown, title=f'Average {y_dropdown} by {x_dropdown}')
    st.plotly_chart(fig, use_container_width=True)


# ## Correlation Analysis
# View what factors may be influencing student performance and well-being

# In[6]:


x_list = ['Weekly_GenAI_Hours', 'Traditional_Study_Hours', 'Perceived_AI_Dependency', 'Tool_Diversity']
y_list = ['Pre_Semester_GPA', 'Post_Semester_GPA', 'Post_Semester_GPA_Difference', 'Burnout_Risk_Level',
          'Anxiety_Level_During_Exams', 'Skill_Retention_Score']

x_dropdown = st.selectbox("X-Axis:", options=x_list, index=x_list.index('Weekly_GenAI_Hours'))
y_dropdown = st.selectbox("Y-Axis:", options=y_list, index=y_list.index('Pre_Semester_GPA'))

prompt_skill_options = list(df['Prompt_Engineering_Skill'].unique())
prompt_skill_filter = st.multiselect("Prompt Engineering Skill", options=prompt_skill_options, default=prompt_skill_options)

filtered_df = df[df['Prompt_Engineering_Skill'].isin(prompt_skill_filter)]

if filtered_df.empty:
    st.warning("Please select at least one Prompt Engineering Skill.")

elif x_dropdown == y_dropdown:
    st.warning("Please select two unique values to plot.")

else:
    fig = px.scatter(
        filtered_df,
        x=x_dropdown,
        y=y_dropdown,
        title=f'{y_dropdown} vs. {x_dropdown}',
        trendline="ols",
        trendline_color_override="red",
        opacity=0.2
    )

    results = px.get_trendline_results(fig)
    model = results.iloc[0]["px_fit_results"]

    intercept, slope = model.params
    r_squared = model.rsquared
    sign = "+" if intercept >= 0 else "-"
    label = f'y = {slope:.2f}x {sign} {abs(intercept):.2f}<br>R² = {r_squared:.3f}'

    fig.add_annotation(
        xref="paper", yref="paper",
        x=0.05, y=0.95,
        text=label,
        showarrow=False,
        align="left",
        bgcolor="rgba(255, 255, 255, 0.8)",
        bordercolor="black",
        borderwidth=1
    )

    st.plotly_chart(fig, use_container_width=True)

