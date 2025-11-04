import torch
import torchtext
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import torch.nn as nn
from torchtext.data import get_tokenizer
from googletrans import Translator

classes = ['Word', 'Sport', 'Business', 'Sci/Tech']

class Check_NEWS(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.first_embedding = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 4)

  def forward(self, text):
    first = self.first_embedding(text)
    _, (hid, _) = self.lstm(first)
    return self.lin(hid[-1])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab = torch.load('new_vocab.pth')

tokenizer = get_tokenizer('basic_english')
def change_words(words):
  return [vocab[i] for i in tokenizer(words)]

model = Check_NEWS(len(vocab))
model.load_state_dict(torch.load('model_new.pth', map_location=device))
model.to(device)
model.eval()


translator = Translator()
new_app = FastAPI(title='AG NEWS CLASSICATIONS')

class TextSchema(BaseModel):
  text: str

class TextOutSchema(BaseModel):
  text: str
  label :str


@new_app.post('/predict/', response_model=TextOutSchema)
async def predict(word: TextSchema):
  translate_text = await translator.translate(word.text, dest='en')
  translate_result = translate_text.text
  text_index = torch.tensor(change_words(word.text), dtype=torch.int64).unsqueeze(0).to(device)

  with torch.no_grad():
    y_pred = model(text_index)
    pred = torch.argmax(y_pred, dim=1).item() #2 вариант (y_pred.argmax(dim=1).item()
    return {'text': translate_result, 'label': classes[pred]}


if __name__ == '__main__':
    uvicorn.run(new_app, host='127.0.0.1', port=8000)