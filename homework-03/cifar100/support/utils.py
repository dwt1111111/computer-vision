from resnet18_model import resnet18
def get_network(args):
    if args.net == 'resnet18': return resnet18()
    raise ValueError(args.net)
