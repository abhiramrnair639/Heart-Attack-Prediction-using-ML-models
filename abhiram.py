import streamlit as st

import joblib

gb_model=joblib.load("model.pkl")
l1=joblib.load("encoder1.pkl")
l2=joblib.load("encoder2.pkl")
l3=joblib.load("encoder3.pkl")
l4=joblib.load("encoder4.pkl")
l5=joblib.load("encoder5.pkl")
l6=joblib.load("encoder6.pkl")
l7=joblib.load("encoder7.pkl")
l8=joblib.load("encoder8.pkl")
l4=joblib.load("encoder9.pkl")
l10=joblib.load("encoder10.pkl")
l11=joblib.load("encoder11.pkl")
l12=joblib.load("encoder12.pkl")
l13=joblib.load("encoder13.pkl")
l14=joblib.load("encoder14.pkl")
s=joblib.load("scaler.pkl")

st.title("analysing_heart_attack_disease")
st.write("Enter Data Description")



Gender=st.selectbox('Enter Your Gender',['female','male'])
Ethencity=st.selectbox('Enter Your Ethencity',['asian','hispanice','black','white','outhers'])
EducationLevel=st.selectbox('Enter Your EducationLevel',['highschool','collage','postgraduate'])
Medication=st.selectbox('Enter Your Medication',['yes','no'])
ChestPainType=st.selectbox('Enter Your ChestPainType',['typical','atypical','non angina'])
Diet=st.selectbox('Enter Your Diet',['healthy','unhealthy'])
ECGResult=st.selectbox('Enter Your ECGResult',['normal','abnormal'])
ExerciseIncludeAngina=st.selectbox('Enter Your ExerciseIncludeAngina ',['yes','no'])
Slope=st.selectbox('Enter Your Slope',['downsloping','upsloping','flat'])
Thalassamia=st.selectbox('Enter Your Thalassamia',['fixed defect','reversible defect','normal'])
Residence=st.selectbox('Enter Your Residence',['suburban','rural','urban'])
EmploymentStatus=st.selectbox('Enter Your Gender',['retired','unemployed','employed'])
MeritalStatus=st.selectbox('Enter Your Merital Status',['single','married','widowed'])
Outcome=st.selectbox('Enter Your Outcome',['heart attack','no heart attack'])




Gender=l1.fit_transform([Gender])[0]
Ethencity=l2.fit_transform([Ethencity])[0]
EducationLevel=l3.fit_transform([EducationLevel])[0]
Medication=l4.fit_transform([Medication])[0]
ChestPainType=l5.fit_transform([ChestPainType])[0]
Diet=l6.fit_transform([Diet])[0]
ECGResult=l7.fit_transform([ECGResult])[0]
ExerciseIncludeAngina=l8.fit_transform([ExerciseIncludeAngina])[0]
Slope=l9.fit_transform([Slope])[0]
Thalassamia=l10.fit_transform([Thalassamia])[0]
Residence=l11.fit_transform([Residence])[0]
EmploymentStatus=l12.fit_transform([EmploymentStatus])[0]
MeritalStatus=l13.fit_transform([MeritalStatus])[0]
Outcome=l14.fit_transform([Outcome])[0]




if st.button("predict"):
    result=gb_model.predict(s.transform([[Gender,Ethencity,EducationLevel,Medication,ChestPainType,Diet,ECGResult,ExerciseIncludeAngina,Slope,
                                      Thalassamia ,Residence,EmploymentStatus,MeritalStatus,Outcome]]))[0]
     # st.success('the output is {}'.format(result))


