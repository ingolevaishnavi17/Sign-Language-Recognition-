from gtts import gTTS
language="en"
text="Machine learning is a subset of Artificial Intelligence (AI) that enables computers to learn from data and make predictions without being explicitly programmed. If you're new to this field, this tutorial will provide a comprehensive understanding of machine learning, its types, algorithms, tools, and practical applications."
# language = "mr"
# text = "मशीन लर्निंग ही आर्टिफिशियल इंटेलिजन्स (AI) ची एक उपशाखा आहे जी संगणकांना डेटामधून शिकण्यास आणि स्पष्टपणे प्रोग्राम न करता भविष्यवाणी करण्यास सक्षम करते. जर तुम्ही या क्षेत्रात नवीन असाल, तर हे ट्यूटोरियल तुम्हाला मशीन लर्निंग, त्याचे प्रकार, अल्गोरिदम, साधने आणि व्यावहारिक अनुप्रयोग यांचे सर्वसमावेशक समज प्रदान करेल."
speech=gTTS(text=text, lang=language,slow=False, tld="com.au")
speech.save("textToSpeech.mp3")

