"""Clairlet student model specifications and portable PyTorch ClairletHead."""

from clairlet.models.clairlet_head import (
    TORCH_AVAILABLE,
    ClairletHeadConfig,
    analyze_teacher_tensor_compatibility,
    estimate_clairlet_head_params,
    student_architecture_specs,
)

__all__ = [
    "TORCH_AVAILABLE",
    "ClairletHeadConfig",
    "analyze_teacher_tensor_compatibility",
    "estimate_clairlet_head_params",
    "student_architecture_specs",
]

if TORCH_AVAILABLE:
    from clairlet.models.clairlet_head import (
        ClairletHead as ClairletHead,
    )
    from clairlet.models.clairlet_head import (
        compute_head_smoke_loss as compute_head_smoke_loss,
    )
    from clairlet.models.clairlet_head import (
        init_clairlet_head_from_teacher as init_clairlet_head_from_teacher,
    )

    __all__ += ["ClairletHead", "compute_head_smoke_loss", "init_clairlet_head_from_teacher"]
