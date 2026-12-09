# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym.utils.task_registry import task_registry

from .mini_cheetah.allgaits import MiniCheetahAllGaits
from .mini_cheetah.config import (
    MiniCheetahAllGaitsCfg,
    MiniCheetahAllGaitsGeometryActionCfg,
    MiniCheetahAllGaitsGeometryCfg,
    MiniCheetahAllGaitsPPO,
    MiniCheetahAllGaitsPsiCfg,
    MiniCheetahAllGaitsPsiPhiCfg,
    MiniCheetahCfg,
    MiniCheetahJointCfg,
    MiniCheetahJointPPO,
    MiniCheetahPPO,
)
from .mini_cheetah.coop_allgaits import MiniCheetahCoopAllGaits
from .mini_cheetah.coop_config import MiniCheetahCoopCfg
from .mini_cheetah.mini_cheetah import MiniCheetah

task_registry.register("mini_cheetah_cpg", MiniCheetah, MiniCheetahCfg(), MiniCheetahPPO())
task_registry.register("mini_cheetah_joint", MiniCheetah, MiniCheetahJointCfg(), MiniCheetahJointPPO())
task_registry.register("mini_cheetah_allgaits", MiniCheetahAllGaits, MiniCheetahAllGaitsCfg(), MiniCheetahAllGaitsPPO())
task_registry.register(
    "mini_cheetah_allgaits_geometry", MiniCheetahAllGaits, MiniCheetahAllGaitsGeometryCfg(), MiniCheetahAllGaitsPPO()
)
task_registry.register(
    "mini_cheetah_allgaits_geometry_action", MiniCheetahAllGaits, MiniCheetahAllGaitsGeometryActionCfg(), MiniCheetahAllGaitsPPO()
)
task_registry.register(
    "mini_cheetah_allgaits_psi", MiniCheetahAllGaits, MiniCheetahAllGaitsPsiCfg(), MiniCheetahAllGaitsPPO()
)
task_registry.register(
    "mini_cheetah_allgaits_psi_phi", MiniCheetahAllGaits, MiniCheetahAllGaitsPsiPhiCfg(), MiniCheetahAllGaitsPPO()
)

task_registry.register("mini_cheetah_coop_allgaits", MiniCheetahCoopAllGaits, MiniCheetahCoopCfg(), MiniCheetahAllGaitsPPO())
