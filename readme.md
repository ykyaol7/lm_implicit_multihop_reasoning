## Implicit multi-hop reasoning

### Requirements
Use python 3.8+ and install the required packages using pip.
```bash
pip install -r requirements.txt
```
### Usage
Running code below will train a model on 2-hop questions using a small dataset. 
The trained model will be saved under `archives/` with the same subdirectory structure as the config file.
```bash
python train.py --config configs/small/2-hop.json
```

To evaluate the trained model, run the following command. 
This will evaluate the model on the test set of the small 2-hop dataset, and save 
the evaluation metrics to `archives/small/2-hop/output/`.
```bash
python evaluate.py --model_path archives/small/2-hop/ 
                   --data_path https://huggingface.co/datasets/ykyao/multi-hop_implicit_reasoning/resolve/main/small/hop2/size_1/test.json
                   --batch_size 64 
```
 
### Datasets
Datasets are uploaded to huggingface in https://huggingface.co/datasets/ykyao/multi-hop_implicit_reasoning.
