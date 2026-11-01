@dataclass(frozen=True)
class AuxLoss:
    fn: Callable                       # (predictions, curr) -> {node_name: scalar}
    during_inference: bool = False     # False => only enters param_grad, never the settle dynamics

AUX_LOSS_REGISTRY: Dict[str, AuxLoss] = {}