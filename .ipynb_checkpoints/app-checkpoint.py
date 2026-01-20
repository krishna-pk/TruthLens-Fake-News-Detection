import streamlit as st
import pickle 

with open("model.pkl","rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl","rb") as f:
    vectorizer = pickle.load(f)

st.title("Fake News Detection System")
st.write("Give any News below and check whether it is Real or Fake")

result = st.text_area("Enter the news text")


if st.button("Check"):
   if result.strip() == "":
      st.warning("Please enter some text")
   else:
       vect_text = vectorizer.transform([result])
       prediction = model.predict(vect_text)[0]
       prob = model.predict_proba(vect_text)[0]

       if prediction ==1:
           st.success(f"Real News \n\n Confidence: {prob[1]:.2f}")
       else:
         st.error(f"Fake News \n\n Confidence: {prob[0]:.2f}")
