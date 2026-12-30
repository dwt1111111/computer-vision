"""PyTorch teaching migration, separate from the legacy Caffe repository."""
import argparse, json
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.transforms.functional import to_tensor

WEIGHTS = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
COCO = WEIGHTS.meta["categories"]

class MiniCoco(Dataset):
    def __init__(self, images, ann, limit):
        data=json.loads(Path(ann).read_text(encoding="utf8")); self.root=Path(images)
        grouped={image["id"]:[] for image in data["images"]}
        for item in data["annotations"]:
            if not item.get("iscrowd", 0): grouped.setdefault(item["image_id"], []).append(item)
        self.items=[(image, grouped.get(image["id"], [])) for image in data["images"][:limit]]
    def __len__(self): return len(self.items)
    def __getitem__(self, index):
        image, annotations=self.items[index]; pil=Image.open(self.root/image["file_name"]).convert("RGB"); w,h=pil.size
        boxes=[]; labels=[]
        for item in annotations:
            x,y,bw,bh=item["bbox"]; x1=max(0,x); y1=max(0,y); x2=min(w,x+bw); y2=min(h,y+bh)
            if x2>x1 and y2>y1 and 0 < item["category_id"] < len(COCO): boxes.append([x1,y1,x2,y2]); labels.append(item["category_id"])
        target={"boxes":torch.tensor(boxes,dtype=torch.float32).reshape(-1,4), "labels":torch.tensor(labels,dtype=torch.int64), "image_id":torch.tensor([image["id"]])}
        return to_tensor(pil),target,image["file_name"]

def collate(batch): return tuple(zip(*batch))
def model(pretrained, local_weights=None):
    net = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    if pretrained:
        if local_weights is None:
            raise ValueError("A local COCO weight file is required for inference.")
        state = torch.load(local_weights, map_location="cpu")
        net.load_state_dict(state)
    return net
def main():
    default_root = Path(__file__).resolve().parent
    default_weight = default_root / "weights" / "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"
    ap=argparse.ArgumentParser(); ap.add_argument("--images",required=True); ap.add_argument("--ann",required=True); ap.add_argument("--out",default=str(default_root / "weights" / "course_checkpoint.pth")); ap.add_argument("--weights",default=str(default_weight)); ap.add_argument("--limit",type=int,default=2); ap.add_argument("--threshold",type=float,default=.7); ap.add_argument("--mode",choices=["infer","train"],required=True); args=ap.parse_args()
    ds=MiniCoco(args.images,args.ann,args.limit); dl=DataLoader(ds,batch_size=1,shuffle=False,collate_fn=collate); dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=model(pretrained=args.mode=="infer", local_weights=args.weights).to(dev)
    if args.mode=="infer":
        net.eval(); outdir=Path("course_predictions"); outdir.mkdir(exist_ok=True); records=[]
        with torch.no_grad():
            for images,_,names in dl:
                result=net([images[0].to(dev)])[0]; raw=len(result["scores"]); keep=result["scores"]>=args.threshold; pic=Image.open(Path(args.images)/names[0]).convert("RGB"); draw=ImageDraw.Draw(pic); detections=[]
                for box,label,score in zip(result["boxes"][keep],result["labels"][keep],result["scores"][keep]):
                    b=[round(float(v),2) for v in box]; text=f"{COCO[int(label)]} {float(score):.3f}"; draw.rectangle(b,outline="red",width=3); draw.text((b[0],max(0,b[1]-12)),text,fill="red"); detections.append({"box_xyxy":b,"category_id":int(label),"category":COCO[int(label)],"score":round(float(score),6)})
                pic.save(outdir/names[0]); records.append({"image":names[0],"raw_prediction_count":raw,"threshold":args.threshold,"drawn_count":len(detections),"detections":detections})
        output_json = default_root / "course_predictions.json"
        output_json.write_text(json.dumps({"weight_file":args.weights,"weight_url":WEIGHTS.url,"categories":len(COCO),"results":records},indent=2),encoding="utf8"); print("inference",len(records),"device",dev); return
    net.train(); images,targets,_=next(iter(dl)); valid=[i for i,t in enumerate(targets) if len(t["boxes"])];
    if not valid: raise RuntimeError("The selected batch has no annotations; choose another mini COCO image.")
    images=[images[i].to(dev) for i in valid]; targets=[{k:v.to(dev) for k,v in targets[i].items()} for i in valid]; opt=torch.optim.SGD(net.parameters(),lr=.001,momentum=.9)
    losses=net(images,targets); total=sum(losses.values()); before=next(net.parameters()).detach().clone(); opt.zero_grad(); total.backward(); opt.step(); change=float((next(net.parameters()).detach()-before).abs().max()); torch.save(net.state_dict(),args.out)
    fresh=model(False).to(dev); fresh.load_state_dict(torch.load(args.out,map_location=dev)); diff=float((next(fresh.parameters())-next(net.parameters())).abs().max()); print(json.dumps({"losses":{k:float(v) for k,v in losses.items()},"total":float(total),"weight_change":change,"reload_max_difference":diff,"checkpoint":args.out},indent=2))
if __name__=="__main__": main()
