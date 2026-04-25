import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

import plotly.express as px
from dash import Dash, dcc, html

df = pd.read_csv(r"C:\Users\YELLAMPATI LUKESH\OneDrive\문서\wpl_data.csv")

df = df.drop_duplicates()
df = df.fillna(0)


X = df[['matches', 'balls_faced']]
y = df['runs']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)



fig_bar = px.bar(df, x='player', y='runs', color='team',
                 title="Runs by Player")

fig_scatter = px.scatter(df, x='balls_faced', y='runs',
                         color='team', size='matches',
                         title="Runs vs Balls Faced")

fig_pie = px.pie(df, names='team', values='runs',
                 title="Team Contribution")

fig_hist = px.histogram(df, x='runs', title="Runs Distribution")

fig_box = px.box(df, y='runs', title="Box Plot of Runs")

fig_violin = px.violin(df, x='team', y='runs',
                       title="Runs Distribution by Team")

fig_line = px.line(df, x='matches', y='runs',
                   title="Matches vs Runs")


app = Dash(__name__)

app.layout = html.Div([

    html.H1("WPL Data Analysis Dashboard",
            style={'textAlign': 'center'}),

    html.H2(f"Model Mean Absolute Error (MAE): {error:.2f}",
            style={'textAlign': 'center', 'color': 'green'}),

    html.P(
        "Interpretation: The model predicts runs with an average error "
        "of around 10 runs. This indicates good prediction performance. "
        "Matches played and balls faced strongly influence total runs scored.",
        style={'fontSize': '18px', 'padding': '10px'}
    ),

    # Bar Chart
    dcc.Graph(figure=fig_bar),
    html.P(
        "Interpretation: This graph shows total runs scored by each player. "
        "Nat Sciver-Brunt and Meg Lanning are among the top scorers.",
        style={'padding': '10px'}
    ),


    dcc.Graph(figure=fig_scatter),
    html.P(
        "Interpretation: Players who face more balls generally score more runs. "
        "This shows a strong positive relationship between balls faced and runs.",
        style={'padding': '10px'}
    ),


    dcc.Graph(figure=fig_pie),
    html.P(
        "Interpretation: This chart shows team-wise contribution to total runs. "
        "Teams like MI and DC contribute a major share of total runs.",
        style={'padding': '10px'}
    ),

   dcc.Graph(figure=fig_hist),
    html.P(
        "Interpretation: Most players scored between 250 and 400 runs, "
        "showing a balanced performance distribution.",
        style={'padding': '10px'}
    ),


    dcc.Graph(figure=fig_box),
    html.P(
        "Interpretation: The box plot helps identify variation and outliers "
        "in runs scored by players.",
        style={'padding': '10px'}
    ),

    # Violin Plot
    dcc.Graph(figure=fig_violin),
    html.P(
        "Interpretation: This graph compares run distributions across teams "
        "and shows consistency of player performances.",
        style={'padding': '10px'}
    ),

    # Line Chart
    dcc.Graph(figure=fig_line),
    html.P(
        "Interpretation: As the number of matches increases, runs also tend "
        "to increase, indicating player consistency over the tournament.",
        style={'padding': '10px'}
    ),

])


if __name__ == '__main__':
    app.run(debug=True)