# C++ & Keras Models


## Implementation of a convolutional neural network in C++ using only standard libraries and comparison of its prediction results with a Keras model

The goal of the work was to create a convolutional neural network in C++, using only standard libraries, and compare its prediction results with the Keras model.

The task of the model is to predict whether an image is a cat, dog, or bird. The QuickDraw image dataset was used to train and validate the models.

### The model task and the prediction results

The two models have similar architectures and were trained for 5 epochs. The C++ model was trained using stochastic gradient descent and took about 1 hour and 40 minutes to train (the model's weights are placed in "weights.bin" file), while the Keras model used mini-batches and the Adam optimizer, so it took about 3 minutes to train.

Model prediction results:
|Cat|Bird|Dog|
|---|---|---|
|<img width="285" height="609" alt="image" src="https://github.com/user-attachments/assets/aab902ad-2bef-4cbd-b766-50e3ba385dab" />|<img width="282" height="609" alt="image" src="https://github.com/user-attachments/assets/52b2acd4-2390-42fa-913e-dc61a1c454c6" />|<img width="283" height="609" alt="image" src="https://github.com/user-attachments/assets/332ad1f6-b531-4ade-9d92-510858e674ba" />|
|<img width="283" height="609" alt="image" src="https://github.com/user-attachments/assets/df4ae5ab-cff4-4714-9b78-46335a21e45a" />|<img width="283" height="609" alt="image" src="https://github.com/user-attachments/assets/e2ae36ed-a361-4892-89df-1db18f586350" />|<img width="284" height="609" alt="image" src="https://github.com/user-attachments/assets/7ea741c6-73a6-4cf2-94af-c6bbc2741b3d" />|

### Google Colab Code

#### Import data from a QuickDraw dataset:
```python
import os
import urllib.request

URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"

classes = [
    "cat",
    "dog",
    "bird"
]

os.makedirs("dataset", exist_ok=True)

for c in classes:
    url = f"{URL}/{c}.npy"
    filename = os.path.join("dataset", f"{c}.npy")

    print(f"Downloading {c} class images...")

    urllib.request.urlretrieve(url, filename)

    print(f"Saved to {filename}")

print("Done!")
```

```python
import numpy as np
for c in classes:
    data = np.load(f"dataset/{c}.npy")

    with open(f"dataset/{c}.bin", "wb") as f:
        f.write(data.tobytes())

    print(f"Saved dataset/{c}.bin")
```


#### Implementation of a convolutional neural network in C++ using only standard libraries:
##### Implementation of a convolutional neural network

```cpp
%%writefile neuralnetwork.cpp

#include <bits/stdc++.h>
using namespace std;

class Layer
{
  public:
    virtual vector<double> forward(vector<double> &input) = 0;
    virtual vector<double> backward(vector<double> &input) = 0;

    virtual void save(ofstream &file) {}
    virtual void load(ifstream &file) {}

    virtual ~Layer() {}
};

class Dense : public Layer
{
  private:
    int input_size, output_size;
    double learning_rate;
    vector<double> input, biases;
    vector<vector<double>> weights_matrix;

  public:
    Dense(int input_size, int output_size, double learning_rate = 0.01)
    {
      this->input_size = input_size;
      this->output_size = output_size;
      this->learning_rate = learning_rate;

      weights_matrix.resize(input_size, vector<double>(output_size));
      biases.resize(output_size);

      random_device rd;
      mt19937 gen(rd());
      normal_distribution<double> dist(0.0, 0.1);

      for(int o = 0; o < output_size; o++)
      {
        for(int i = 0; i < input_size; i++){
          weights_matrix[i][o] = dist(gen);
        }
        biases[o] = dist(gen);
      }
    }

    vector<double> forward(vector<double> &input) override
    {
      this->input = input;
      vector<double> output(output_size);

      for(int o = 0; o < output_size; o++)
      {
        output[o] = biases[o];

        for(int i = 0; i < input_size; i++){
          output[o] += input[i] * weights_matrix[i][o];
        }
      }

      return output;
    }

    virtual vector<double> backward(vector<double> &output)
    {
      vector<double> input(input_size, 0.0);

      for(int o = 0; o < output_size; o++)
      {
        for(int i = 0; i < input_size; i++){
          input[i] += weights_matrix[i][o] * output[o];
          weights_matrix[i][o] -= this->input[i] * output[o] * learning_rate;
        }

        biases[o] -= output[o] * learning_rate;
      }

      return input;
    }

    void save(ofstream &file) override
    {
      for(auto row:weights_matrix)
      {
        for(auto elem:row)
        {
          file.write((char*)&elem, sizeof(double));
        }
      }

      for(auto elem:biases)
      {
        file.write((char*)&elem, sizeof(double));
      }
    }

    void load(ifstream &file) override
    {
      for(int i = 0; i < input_size; i++)
      {
        file.read(
          (char*)weights_matrix[i].data(),
          output_size * sizeof(double)
        );
      }

      file.read(
        (char*)biases.data(),
        output_size * sizeof(double)
      );
    }
};

class Conv : public Layer
{
  private:
    int kernel_width, kernel_height, input_width, input_height, kernels;
    double learning_rate;
    vector<double> input, biases;
    vector<vector<vector<double>>> kernels_matrix;

  public:
    Conv(int input_width, int input_height, int kernel_width, int kernel_height, int kernels, double learning_rate = 0.01)
    {
      this->input_width = input_width;
      this->input_height = input_height;

      this->kernel_width = kernel_width;
      this->kernel_height = kernel_height;

      this->kernels = kernels;
      this->learning_rate = learning_rate;

      kernels_matrix.resize(kernels, vector<vector<double>>(kernel_height, vector<double>(kernel_width)));
      biases.resize(kernels);

      random_device rd;
      mt19937 gen(rd());
      normal_distribution<double> dist(0.0, 0.1);

      for(int i = 0; i < kernels; i++)
      {
        for(int h = 0; h < kernel_height; h++)
        {
          for(int w = 0; w < kernel_width; w++){
            kernels_matrix[i][h][w] = dist(gen);
          }
        }
        biases[i] = dist(gen);
      }
    }

    vector<double> forward(vector<double> &input) override
    {
      this->input = input;
      vector<double> output((input_width-kernel_width+1)*(input_height-kernel_height+1)*kernels);

      for(int k = 0, o = 0; k < kernels; k++)
      {
        for(int h = 0; h <= input_height-kernel_height; h++)
        {
          for(int w = 0; w <= input_width-kernel_width; w++, o++)
          {
            output[o] = biases[k];

            for(int hi = 0; hi < kernel_height; hi++)
            {
              for(int wi = 0; wi < kernel_width; wi++)
              {
                output[o] += input[(h+hi)*input_width+(w+wi)] * kernels_matrix[k][hi][wi];
              }
            }
          }
        }
      }

      return output;
    }

    virtual vector<double> backward(vector<double> &output)
    {
      vector<double> input(input_width * input_height,0.0);

      for(int k = 0, o = 0; k < kernels; k++)
      {
        for(int h = 0; h <= input_height-kernel_height; h++)
        {
          for(int w = 0; w <= input_width-kernel_width; w++, o++)
          {
            biases[k] -= learning_rate * output[o];

            for(int hi = 0; hi < kernel_height; hi++)
            {
              for(int wi = 0; wi < kernel_width; wi++)
              {
                input[(h+hi)*input_width+(w+wi)] += kernels_matrix[k][hi][wi] * output[o];
                kernels_matrix[k][hi][wi] -= learning_rate * this->input[(h+hi)*input_width+(w+wi)] * output[o];
              }
            }
          }
        }
      }

      return input;
    }

    void save(ofstream &file) override
    {
      for(int k = 0; k < kernels; k++)
      {
        for(const auto &row:kernels_matrix[k])
        {
          for(const auto &elem:row)
          {
            file.write((char*)&elem, sizeof(double));
          }
        }
      }

      for(auto elem:biases)
      {
        file.write((char*)&elem, sizeof(double));
      }
    }

    void load(ifstream &file) override
    {
      for(int k = 0; k < kernels; k++)
      {
        for(int h = 0; h < kernel_height; h++)
        {
          file.read(
            (char*)kernels_matrix[k][h].data(),
            kernel_width * sizeof(double)
          );
        }
      }

      file.read(
        (char*)biases.data(),
        kernels * sizeof(double)
      );
    }
};

class MaxPool : public Layer
{
  private:
    int pool_width, pool_height, input_width, input_height, kernels;
    vector<double> input;
    vector<int> max_indexes;

  public:
    MaxPool(int input_width, int input_height, int kernels, int pool_width, int pool_height)
    {
      this->input_width = input_width;
      this->input_height = input_height;
      this->kernels = kernels;
      this->pool_width = pool_width;
      this->pool_height = pool_height;
    }

    vector<double> forward(vector<double> &input) override
    {
      this->input = input;
      vector<double> output((input_height - pool_height + 1)*(input_width - pool_width + 1)*kernels);
      max_indexes.resize((input_height - pool_height + 1)*(input_width - pool_width + 1)*kernels);

      for(int k = 0; k < kernels; k++)
      {
        for(int h = 0; h <= input_height - pool_height; h++)
        {
          for(int w = 0; w <= input_width - pool_width; w++)
          {
            output[k * (input_width - pool_width + 1) * (input_height - pool_height + 1) + h * (input_width - pool_width + 1) + w] = input[k*input_width*input_height + h*input_width + w];

            for(int hi = 0; hi < pool_height; hi++)
            {
              for(int wi = 0; wi < pool_width; wi++)
              {
                if(output[k * (input_width - pool_width + 1) * (input_height - pool_height + 1) + h * (input_width - pool_width + 1) + w] <= input[k*input_width*input_height + (h+hi)*input_width+(w+wi)])
                {
                  output[k * (input_width - pool_width + 1) * (input_height - pool_height + 1) + h * (input_width - pool_width + 1) + w] = input[k*input_width*input_height + (h+hi)*input_width+(w+wi)];
                  max_indexes[k * (input_width - pool_width + 1) * (input_height - pool_height + 1) + h * (input_width - pool_width + 1) + w] = k*input_width*input_height + (h+hi)*input_width+(w+wi);
                }
              }
            }
          }
        }
      }

      return output;
    }

    virtual vector<double> backward(vector<double> &output)
    {
      vector<double> input(input_height*input_width*kernels, 0.0);

      for(int i = 0; i < max_indexes.size(); i++)
      {
          input[max_indexes[i]] += output[i];
      }

      return input;
    }
};

class ReLU : public Layer
{
  private:
    vector<double> input;

  public:
    vector<double> forward(vector<double> &input) override
    {
      this->input = input;
      vector<double> output(this->input.size());

      for(int i = 0; i < this->input.size(); i++){
          output[i] = max(0.0, input[i]);
      }

      return output;
    }

    virtual vector<double> backward(vector<double> &output)
    {
      vector<double> input(this->input.size());

      for(int i = 0; i < this->input.size(); i++){
          input[i] = (this->input[i] <= 0) ? 0 : output[i];
      }

      return input;
    }
};

class Softmax {
  public:
    static vector<double> activate(const vector<double>& logits)
    {
      vector<double> output(logits.size());

      double max_val = logits[0];

      for (double val : logits) {
        if (val > max_val) max_val = val;
      }

      double sum = 0.0;
      for (int i = 0; i < logits.size(); i++) {
        output[i] = exp(logits[i] - max_val);
        sum += output[i];
      }

      for (int i = 0; i < logits.size(); i++) {
        output[i] /= sum;
      }

      return output;
    }
};

class CrossEntropy
{
  private:
    vector<double> prediction;
    vector<double> target;

  public:
    double forward(vector<double>& prediction, vector<double>& target)
    {
      this->prediction = prediction;
      this->target = target;

      double loss = 0.0;

      for(int i = 0; i < this->prediction.size(); i++)
      {
        loss -= this->target[i] * log(this->prediction[i] + 1e-15);
      }

      return loss;
    }

    vector<double> backward()
    {
      vector<double> gradient(this->prediction.size());

      for(int i = 0; i < this->prediction.size(); i++)
      {
        gradient[i] = this->prediction[i] - this->target[i];
      }

      return gradient;
    }
};

class NeuralNetwork
{
  private:
    vector<Layer*> layers;

  public:
    void add(Layer* layer)
    {
      layers.push_back(layer);
    }

    vector<double> forward(vector<double> input)
    {
      for(auto layer : layers)
      {
        input = layer->forward(input);
      }

      return input;
    }

    void backward(vector<double> output)
    {
      for(int i = layers.size()-1; i >= 0; i--)
      {
        output = layers[i]->backward(output);
      }
    }

    void save(string path)
    {
      ofstream file(path, ios::binary);

      for(auto layer : layers)
      {
          layer->save(file);
      }
    }

    void load(string path)
    {
      ifstream file(path, ios::binary);

      for(auto layer : layers)
      {
          layer->load(file);
      }
    }

    ~NeuralNetwork()
    {
      for(auto layer : layers)
      {
        delete layer;
      }
    }
};
```
##### Creating a model with its layers:

```cpp
%%writefile model.cpp

#include <bits/stdc++.h>
#include "neuralnetwork.cpp"

NeuralNetwork my_model()
{
  NeuralNetwork nn;

  nn.add(new Conv(28, 28, 3, 3, 32));
  nn.add(new ReLU());
  nn.add(new MaxPool(26, 26, 32, 2, 2));

  nn.add(new Dense(25*25*32, 128));
  nn.add(new ReLU());
  nn.add(new Dense(128, 3));

  return nn;
}
```

##### Functions to load data:

```cpp
%%writefile dataread.cpp

#include <bits/stdc++.h>

vector<string> classes = {"cat", "dog", "bird"};

struct Example
{
  vector<double> target, image;
};

vector<double> unsigned_char_to_double(vector<unsigned char> unchar)
{
  vector<double> result(unchar.size());
  for (int i = 0; i < unchar.size(); i++)
  {
    result[i] = unchar[i]*1./255.;
  }
  return result;
}

void read_file(string path, vector<Example> &data, int label, int image_size, int num = 2000)
{
  ifstream file(path, ios::binary);
  vector<unsigned char> image(image_size);
  vector<double> target(classes.size(), 0.0);

  target[label] = 1.0;

  while (file.read((char*)image.data(), image_size) and num--)
  {
    data.push_back({target, unsigned_char_to_double(image)});
  }
}
```

##### Training a model:

```cpp
%%writefile train.cpp

#include <bits/stdc++.h>
#include "model.cpp"
#include "dataread.cpp"

using namespace std;

double calculate_accuracy(NeuralNetwork &nn, const vector<Example> &examples)
{
  int correct = 0;
  vector<double> prediction;

  for(auto &example:examples)
  {
    prediction = Softmax::activate(nn.forward(example.image));

    int max_value_index = 0;

    for(int i = 0; i < prediction.size(); i++)
    {
      if(prediction[i] > prediction[max_value_index])
      {
        max_value_index = i;
      }
    }
    if(example.target[max_value_index] == 1) correct++;
  }

  return (correct*1.)/examples.size();
}

int main() {
  vector<Example> data;

  for(int i = 0; i < classes.size(); i++){
    read_file("dataset/"+classes[i]+".bin", data, i, 784);
  }

  NeuralNetwork nn = my_model();
  CrossEntropy loss;

  vector<double> prediction;

  mt19937 gen(42);
  shuffle(data.begin(), data.end(), gen);

  int split = data.size() * 0.8;

  vector<Example> train(data.begin(), data.begin() + split);
  vector<Example> validation(data.begin() + split, data.end());

  for(int epochs = 0; epochs < 5; epochs++)
  {
    cout << "-----\nEpoch = " << epochs << "\n";
    shuffle(train.begin(), train.end(), gen);

    cout << "0% - " << flush;
    int percent = 0;

    for (int i = 0; i < train.size(); i++)
    {
      Example example = train[i];

      prediction = Softmax::activate(nn.forward(example.image));
      loss.forward(prediction, example.target);
      nn.backward(loss.backward());

      if((i*100)/train.size() > percent)
      {
        cout << (i*100)/train.size() << "% - " << flush;
        if(percent / 20 < (i*100)/train.size() / 20) cout << endl;
        percent = (i*100)/train.size();
      }
    }

    cout << "100%\n"  << flush;

    nn.save("weights.bin");

    cout<<fixed<<setprecision(6)<<"Training accuracy : "<<calculate_accuracy(nn, train)<<"\n";
    cout<<fixed<<setprecision(6)<<"Validation accuracy : "<<calculate_accuracy(nn, validation)<<"\n";
  }

  return 0;
}
```

```bash
!g++ train.cpp -o main
!./main
```

```text
-----
Epoch = 0
0% - 1% - 2% - 3% - 4% - 5% - 6% - 7% - 8% - 9% - 10% - 11% - 12% - 13% - 14% - 15% - 16% - 17% - 18% - 19% - 20% - 
21% - 22% - 23% - 24% - 25% - 26% - 27% - 28% - 29% - 30% - 31% - 32% - 33% - 34% - 35% - 36% - 37% - 38% - 39% - 40% - 
41% - 42% - 43% - 44% - 45% - 46% - 47% - 48% - 49% - 50% - 51% - 52% - 53% - 54% - 55% - 56% - 57% - 58% - 59% - 60% - 
61% - 62% - 63% - 64% - 65% - 66% - 67% - 68% - 69% - 70% - 71% - 72% - 73% - 74% - 75% - 76% - 77% - 78% - 79% - 80% - 
81% - 82% - 83% - 84% - 85% - 86% - 87% - 88% - 89% - 90% - 91% - 92% - 93% - 94% - 95% - 96% - 97% - 98% - 99% - 100%
Training accuracy : 0.756458
Validation accuracy : 0.700833
-----
Epoch = 1
0% - 1% - 2% - 3% - 4% - 5% - 6% - 7% - 8% - 9% - 10% - 11% - 12% - 13% - 14% - 15% - 16% - 17% - 18% - 19% - 20% - 
21% - 22% - 23% - 24% - 25% - 26% - 27% - 28% - 29% - 30% - 31% - 32% - 33% - 34% - 35% - 36% - 37% - 38% - 39% - 40% - 
41% - 42% - 43% - 44% - 45% - 46% - 47% - 48% - 49% - 50% - 51% - 52% - 53% - 54% - 55% - 56% - 57% - 58% - 59% - 60% - 
61% - 62% - 63% - 64% - 65% - 66% - 67% - 68% - 69% - 70% - 71% - 72% - 73% - 74% - 75% - 76% - 77% - 78% - 79% - 80% - 
81% - 82% - 83% - 84% - 85% - 86% - 87% - 88% - 89% - 90% - 91% - 92% - 93% - 94% - 95% - 96% - 97% - 98% - 99% - 100%
Training accuracy : 0.852917
Validation accuracy : 0.783333
-----
Epoch = 2
0% - 1% - 2% - 3% - 4% - 5% - 6% - 7% - 8% - 9% - 10% - 11% - 12% - 13% - 14% - 15% - 16% - 17% - 18% - 19% - 20% - 
21% - 22% - 23% - 24% - 25% - 26% - 27% - 28% - 29% - 30% - 31% - 32% - 33% - 34% - 35% - 36% - 37% - 38% - 39% - 40% - 
41% - 42% - 43% - 44% - 45% - 46% - 47% - 48% - 49% - 50% - 51% - 52% - 53% - 54% - 55% - 56% - 57% - 58% - 59% - 60% - 
61% - 62% - 63% - 64% - 65% - 66% - 67% - 68% - 69% - 70% - 71% - 72% - 73% - 74% - 75% - 76% - 77% - 78% - 79% - 80% - 
81% - 82% - 83% - 84% - 85% - 86% - 87% - 88% - 89% - 90% - 91% - 92% - 93% - 94% - 95% - 96% - 97% - 98% - 99% - 100%
Training accuracy : 0.905000
Validation accuracy : 0.749167
-----
Epoch = 3
0% - 1% - 2% - 3% - 4% - 5% - 6% - 7% - 8% - 9% - 10% - 11% - 12% - 13% - 14% - 15% - 16% - 17% - 18% - 19% - 20% - 
21% - 22% - 23% - 24% - 25% - 26% - 27% - 28% - 29% - 30% - 31% - 32% - 33% - 34% - 35% - 36% - 37% - 38% - 39% - 40% - 
41% - 42% - 43% - 44% - 45% - 46% - 47% - 48% - 49% - 50% - 51% - 52% - 53% - 54% - 55% - 56% - 57% - 58% - 59% - 60% - 
61% - 62% - 63% - 64% - 65% - 66% - 67% - 68% - 69% - 70% - 71% - 72% - 73% - 74% - 75% - 76% - 77% - 78% - 79% - 80% - 
81% - 82% - 83% - 84% - 85% - 86% - 87% - 88% - 89% - 90% - 91% - 92% - 93% - 94% - 95% - 96% - 97% - 98% - 99% - 100%
Training accuracy : 0.941667
Validation accuracy : 0.770000
-----
Epoch = 4
0% - 1% - 2% - 3% - 4% - 5% - 6% - 7% - 8% - 9% - 10% - 11% - 12% - 13% - 14% - 15% - 16% - 17% - 18% - 19% - 20% - 
21% - 22% - 23% - 24% - 25% - 26% - 27% - 28% - 29% - 30% - 31% - 32% - 33% - 34% - 35% - 36% - 37% - 38% - 39% - 40% - 
41% - 42% - 43% - 44% - 45% - 46% - 47% - 48% - 49% - 50% - 51% - 52% - 53% - 54% - 55% - 56% - 57% - 58% - 59% - 60% - 
61% - 62% - 63% - 64% - 65% - 66% - 67% - 68% - 69% - 70% - 71% - 72% - 73% - 74% - 75% - 76% - 77% - 78% - 79% - 80% - 
81% - 82% - 83% - 84% - 85% - 86% - 87% - 88% - 89% - 90% - 91% - 92% - 93% - 94% - 95% - 96% - 97% - 98% - 99% - 100%
Training accuracy : 0.969583
Validation accuracy : 0.784167
```

###### Loading model weights onto a PC:

```python
from google.colab import files

files.download("weights.bin")
```

#### Loading the model's weights and making a prediction of a C++ model:

```cpp
%%writefile test.cpp

#include <bits/stdc++.h>
#include "model.cpp"
#include "dataread.cpp"

using namespace std;

int main() {

  vector<Example> data;
  read_file("test.bin", data, 0, 784);

  NeuralNetwork nn = my_model();

  nn.load("weights.bin");

  vector<double> prediction;

  for (auto example : data)
  {
    prediction = Softmax::activate(nn.forward(example.image));
    int max_value_index = 0;

    for(int i = 0; i < prediction.size(); i++)
    {
      if(prediction[i] > prediction[max_value_index])
      {
        max_value_index = i;
      }
    }

    for(int i = 0; i < classes.size(); i++)
    {
      cout<<fixed<<left<<setw(7)<<setprecision(6)<<classes[i]<<" :\t "<<prediction[i]<<"\n";
    }

    cout<<"\nIt's a "<<classes[max_value_index]<<"!\n";
  }

  return 0;
}
```

```bash
!g++ test.cpp -o test
!./test
```

#### Implementation of a convolutional neural network in python using Keras:

##### Implementation of a convolutional neural network

```python
import keras
from keras import layers

number_of_samples = 2000

class Data:
  def __init__(self):
    self.X = []
    self.Y = []

  def __getitem__(self, pos):
      data = Data()
      data.X = self.X[pos]
      data.Y = self.Y[pos]
      return data

  def __len__(self):
      return len(self.X)

full = Data()

for i in range(len(classes)):
  data = np.load(f"dataset/{classes[i]}.npy")
  data = data.reshape(-1, 28, 28, 1)

  full.X.append(data[:number_of_samples])
  full.Y.append([i]*number_of_samples)

full.X = np.concatenate(full.X, axis=0).astype("float32") / 255.0
full.Y = np.concatenate(full.Y, axis=0)

permutation = np.random.permutation(len(full))
full.X = full.X[permutation]
full.Y = full.Y[permutation]

model = keras.Sequential(
  [
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dense(len(classes), activation="softmax")
  ]
)


model.compile(
  optimizer="adam",
  loss="sparse_categorical_crossentropy",
  metrics=["accuracy"]
)

train = full[:(int)(len(full)*0.8)]
test = full[len(train):]

model.fit(train.X, train.Y, epochs=5, batch_size=64, validation_data=(test.X, test.Y))
```

```text
Epoch 1/5
75/75 ━━━━━━━━━━━━━━━━━━━━ 5s 49ms/step - accuracy: 0.6698 - loss: 0.7657 - val_accuracy: 0.7325 - val_loss: 0.6364
Epoch 2/5
75/75 ━━━━━━━━━━━━━━━━━━━━ 3s 44ms/step - accuracy: 0.7898 - loss: 0.5394 - val_accuracy: 0.7617 - val_loss: 0.5764
Epoch 3/5
75/75 ━━━━━━━━━━━━━━━━━━━━ 3s 35ms/step - accuracy: 0.8152 - loss: 0.4649 - val_accuracy: 0.7800 - val_loss: 0.5616
Epoch 4/5
75/75 ━━━━━━━━━━━━━━━━━━━━ 3s 33ms/step - accuracy: 0.8435 - loss: 0.4065 - val_accuracy: 0.7892 - val_loss: 0.5182
Epoch 5/5
75/75 ━━━━━━━━━━━━━━━━━━━━ 3s 35ms/step - accuracy: 0.8669 - loss: 0.3515 - val_accuracy: 0.7983 - val_loss: 0.5119
```

#### Making a prediction of a Keras model:

```python
def keras_model_predict():
  img = np.load("test.npy")
  img = img.reshape(1, 28, 28, 1)
  prediction = model.predict(img)

  for i in range(len(classes)):
    print(f"{classes[i]} \t:\t {prediction[0][i]:.6f}")

  print(f"\nIt's a {classes[np.argmax(prediction)]}")
```

#### Manual testing

The code below creates an interactive canvas where the user can draw an image and run a prediction using the trained models.

The implementation of the code below was developed with the assistance of an LLM (ChatGPT).

```python
from IPython.display import HTML, display
from google.colab import output
from PIL import Image
import base64
import io
import numpy as np
import subprocess
from ipywidgets import Output


out = Output()


display(HTML("""
<canvas id="canvas" width="280" height="280"
        style="border:1px solid black;background:white;"></canvas>

<br><br>

<button onclick="clearCanvas()">Clear</button>
<button onclick="predictCanvas()">Predict</button>


<script>

var canvas = document.getElementById("canvas");
var ctx = canvas.getContext("2d");


ctx.fillStyle = "white";
ctx.fillRect(0,0,280,280);


ctx.lineWidth = 18;
ctx.lineCap = "round";
ctx.strokeStyle = "black";


let drawing = false;


canvas.onmousedown = function(e){
    drawing = true;
    ctx.beginPath();
    ctx.moveTo(e.offsetX,e.offsetY);
};


canvas.onmousemove = function(e){

    if(!drawing) return;

    ctx.lineTo(e.offsetX,e.offsetY);
    ctx.stroke();

};


canvas.onmouseup = function(){
    drawing = false;
};


canvas.onmouseleave = function(){
    drawing = false;
};



function clearCanvas(){

    ctx.fillStyle="white";
    ctx.fillRect(0,0,280,280);

}



function predictCanvas(){

    google.colab.kernel.invokeFunction(
        "notebook.predict_image",
        [canvas.toDataURL()],
        {}
    );

}

</script>
"""))


display(out)



def keras_model_predict():

    img = np.load("test.npy")

    img = img.astype("float32") / 255.0

    img = img.reshape(1,28,28,1)


    prediction = model.predict(
        img,
        verbose=0
    )[0]


    print()


    for i in range(len(classes)):

        print(
            f"{classes[i]:10s} : {prediction[i]:.6f}"
        )


    print()

    print(
        "It's a",
        classes[np.argmax(prediction)]
    )




def predict_image(data):

    data = data.split(",")[1]


    image = Image.open(
        io.BytesIO(base64.b64decode(data))
    )


    image = image.convert("L")

    image = image.resize(
        (28,28)
    )


    arr = np.array(image)

    arr = 255 - arr

    arr = arr.astype(np.uint8)



    # C++
    arr.tofile(
        "test.bin"
    )


    # Keras
    np.save(
        "test.npy",
        arr.reshape(28,28,1)
    )



    with out:

        out.clear_output(wait=True)


        print("="*40)
        print("C++ MODEL")
        print("="*40)


        try:

            result = subprocess.run(
                ["./test"],
                capture_output=True,
                text=True
            )


            print(result.stdout)


            if result.stderr:

                print("ERROR:")
                print(result.stderr)


        except Exception as e:

            print(
                "Cannot run ./test"
            )

            print(e)



        print()

        print("="*40)
        print("KERAS MODEL")
        print("="*40)


        keras_model_predict()




try:
    output.unregister_callback(
        "notebook.predict_image"
    )
except:
    pass



output.register_callback(
    "notebook.predict_image",
    predict_image
)
```

<img width="1725" height="489" alt="image" src="https://github.com/user-attachments/assets/2bbdd5c4-a994-4edd-83bf-1d4db733d6e0" />
<img width="1725" height="523" alt="image" src="https://github.com/user-attachments/assets/b7e83aa1-5c24-416c-bbe9-06257c401896" />
