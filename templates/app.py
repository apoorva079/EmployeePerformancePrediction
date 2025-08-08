
from flask import Flask, render_template, request
import numpy as np
import pickle
import pandas as pd

app = Flask(__name__)
model = pickle.load(open('gwp.pkl', 'rb'))

feature_cols = ['targeted_productivity', 'smv', 'over_time', 'incentive',
       'idle_time', 'idle_men', 'no_of_style_change', 'no_of_workers',
       'month', 'quarter_Quarter3', 'quarter_Quarter4', 'quarter_Quarter5',
       'department_sewing', 'day_Saturday', 'day_Sunday', 'day_Thursday',
       'day_Tuesday', 'day_Wednesday', 'team_2', 'team_3', 'team_4', 'team_5',
       'team_6', 'team_7', 'team_8', 'team_9', 'team_10', 'team_11', 'team_12']

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        quarter = request.form['quarter']
        department = request.form['department']
        day = request.form['day']
        team = request.form['team']
        targeted_productivity = float(request.form['targeted_productivity'])
        smv = float(request.form['smv'])
        over_time = float(request.form['over_time'])
        incentive = float(request.form['incentive'])
        idle_time = float(request.form['idle_time'])
        idle_men = float(request.form['idle_men'])
        no_of_style_change = float(request.form['no_of_style_change'])
        no_of_workers = float(request.form['no_of_workers'])
        month = int(request.form['month'])

        input_data = pd.DataFrame(np.zeros((1, len(feature_cols))), columns=feature_cols)

        input_data['targeted_productivity'] = targeted_productivity
        input_data['smv'] = smv
        input_data['over_time'] = over_time
        input_data['incentive'] = incentive
        input_data['idle_time'] = idle_time
        input_data['idle_men'] = idle_men
        input_data['no_of_style_change'] = no_of_style_change
        input_data['no_of_workers'] = no_of_workers
        input_data['month'] = month
        
        if f'quarter_{quarter}' in input_data.columns:
            input_data[f'quarter_{quarter}'] = 1
        if f'department_{department.lower()}' in input_data.columns:
            input_data[f'department_{department.lower()}'] = 1
        if f'day_{day}' in input_data.columns:
            input_data[f'day_{day}'] = 1
        if f'team_{team}' in input_data.columns:
            input_data[f'team_{team}'] = 1

        prediction = model.predict(input_data)[0]

        if prediction > 0.8:
            prediction_text = 'Based on the given input, the employee is highly productive.'
        elif prediction >= 0.5:
            prediction_text = 'Based on the given input, the employee is medium productive.'
        else:
            prediction_text = 'Based on the given input, the employee is not productive.'

        return render_template('submit.html', prediction_text=prediction_text)

    return render_template('predict.html')

@app.route("/about")
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True)