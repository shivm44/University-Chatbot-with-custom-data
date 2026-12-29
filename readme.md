# 🎓 GGV CSIT Chatbot

A smart, context-aware Helpdesk for **CSIT programs at Guru Ghasidas Vishwavidyalaya (GGV)**.
Built using **Python**, **NLTK**, and **fuzzy matching**, this chatbot provides detailed academic, faculty, and admission-related information.
It also saves the chat data in a separate folder by asking the user whether they want to save the data or not.
It uses Pure python code and currently it has limited data only about the department.

## 🚀 - Ideas to implement later:

  1). Expand the chatbot's data to cover the entire university, not just the CSIT department.
  2). Integrate a free, open-source AI model to turn the bot into a RAG (Retrieval-Augmented Generation) chatbot.
3). Refactor the code into a more modular, object-oriented design, replacing long if-else chains.
4). Add a feedback system where users rate responses, and use the ratings to improve the bot.
5). Explore tree-based data structures for organising and searching the chatbot data.


---

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install nltk colorama
```

### 2. Run the Chatbot

```bash
python ggu_csit_chatbot.py
```

---

## ✨ Features

| Feature                    | Description                                                                                       |
| -------------------------- | ------------------------------------------------------------------------------------------------- |
| 📁 **JSON Data File**      | All chatbot data is stored in `ggu_data.json`, making it easy to update without modifying code    |
| 📚 **Detailed Courses**    | Semester-wise syllabus for MCA, M.Sc. CS, M.Sc. IT, Integrated programs, and Ph.D.                |
| 👩‍🏫 **Faculty Profiles** | Includes qualifications, subjects taught, ORCID, Google Scholar links, patents, and joining dates |
| 💰 **Fee Breakdown**       | Complete fee structure with per-semester, total cost, and hostel fees (boys & girls)              |
| 🔍 **Fuzzy Matching**      | Handles typos like *“facuty”*, *“cours”*, *“addmission”*                                          |
| 🧠 **Context Memory**      | Remembers previous queries (e.g., “MCA” → “what about fees?”)                                     |
| 🎯 **Specific Lookups**    | Instantly fetch faculty details (e.g., “Tell me about Dr. Shrivas”)                               |

---

## 🧠 How It Works

The chatbot uses:

* **Python** for core development
* **NLTK** for natural language processing
* Rule-based + fuzzy matching logic for understanding user queries
* A structured JSON database (`ggu_data.json`) for fast and flexible responses

---

## 💬 Example Queries

Try asking:

```
Tell me about MCA
MCA syllabus
What are the fees
Who is Dr. Babita Majhi
Tell me about Shrivas
What is the exam pattern
PhD admission
```

---

## 📂 Project Structure

```
.
├── ggu_csit_chatbot.py   # Main chatbot script
├── ggu_data.json         # Data source (courses, faculty, fees, etc.)
├── README.md             # Project documentation
```

---

## 🔧 Customization

* Edit `ggu_data.json` to:

  * Add new courses
  * Update faculty profiles
  * Modify fee structures
* No need to change the Python code for most updates

---

## 📌 Requirements

* **Python** 3.x
* Libraries:

  * **NLTK**
  * **Colorama**

---

## 🌟 Future Improvements

* Web-based interface (Flask/Django)
* Voice input support
* Integration with university APIs
* Multi-language support

---

## 📜 License

This project is for educational purposes. You can modify and extend it as needed.
