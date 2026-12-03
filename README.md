# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.




## DESIGN STEPS
### STEP 1: 

Load data, create word/tag mappings, and group sentences.

### STEP 2: 

Convert sentences to index sequences, pad to fixed length, and split into training/testing sets.

### STEP 3: 

Define dataset and DataLoader for batching.

### STEP 4: 

Build a bidirectional LSTM model for sequence tagging.

### STEP 5: 
Train the model over multiple epochs, tracking loss.


### STEP 6: 

Evaluate model accuracy, plot loss curves, and visualize predictions on a sample.



## PROGRAM

### Name:S.Nithyasri

### Register Number:212225040289

```python
class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, tagset_size,
                 embedding_dim=64, hidden_dim=64):

        super(BiLSTMTagger, self).__init__()

        # Embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=word2idx["ENDPAD"]
        )

        # Bidirectional LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        # Fully connected output layer
        self.fc = nn.Linear(hidden_dim * 2, tagset_size)
def forward(self, input_ids):
        # Convert word indices into embeddings
        embedded = self.embedding(input_ids)

        # Pass embeddings through BiLSTM
        lstm_out, _ = self.lstm(embedded)

        # Generate tag predictions
        outputs = self.fc(lstm_out)

        return outputs
        


model = BiLSTMTagger(
    vocab_size=len(word2idx) + 1,
    tagset_size=len(tag2idx)
).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# Training and Evaluation Functions
def train_model(model, train_loader, test_loader, loss_fn, optimizer, epochs=3):
   
    train_losses = []
    val_losses = []

    for epoch in range(epochs):

        # Training
        model.train()
        total_train_loss = 0

        for batch in train_loader:

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            # Forward propagation
            outputs = model(input_ids)

            # Ignore padded words during loss calculation
            mask = input_ids != word2idx["ENDPAD"]

            loss = loss_fn(
                outputs[mask],
                labels[mask]
            )

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0

        with torch.no_grad():

            for batch in test_loader:

                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids)

                mask = input_ids != word2idx["ENDPAD"]

                loss = loss_fn(
                    outputs[mask],
                    labels[mask]
                )

                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(test_loader)
        val_losses.append(avg_val_loss)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Training Loss: {avg_train_loss:.4f} "
            f"Validation Loss: {avg_val_loss:.4f}"
        )
       return train_losses, val_losses


```

### OUTPUT

## Loss Vs Epoch Plot

<img width="715" height="567" alt="image" src="https://github.com/user-attachments/assets/706d8b34-5c9b-42b3-b2e4-d5c3c060776a" />


### Sample Text Prediction

<img width="402" height="541" alt="image" src="https://github.com/user-attachments/assets/dd9802e5-1f61-4b3d-ad5e-d1ec952e07da" />

## RESULT
Thus, an LSTM-based model for recognizing the named entities in the text has been developed successfully.
