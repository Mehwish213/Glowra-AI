import torch
for name in ["acne_model.pt", "pigmentation_model.pt", "fatigue_model.pt"]:
    print("="*40)
    print(name)
    data = torch.load(name, map_location="cpu", weights_only=False)
    print("Type:", type(data))
    if isinstance(data, dict):
        print("Keys:", list(data.keys())[:5])
        # pehli 2 keys ki shape dekho
        for k in list(data.keys())[:2]:
            print(k, data[k].shape if hasattr(data[k], 'shape') else type(data[k]))
    else:
        print("Ye poora model hai, state_dict nahi hai!")
        print(data)