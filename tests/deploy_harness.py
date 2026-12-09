"""Runs deploy_policy (kuka_infra.deploy.run) on fake_kuka + fake_policy_server, for the terminal tests.

    python tests/deploy_harness.py PORT_FILE --policy pi05 --task tee_place --no-cameras --view none ...

The pi05 policy's port file is PORT_FILE and its services are the fakes (fake_kuka for fri_imp, fake_policy_server
for the policy server), so nothing touches a robot, gripper, camera or GPU.
"""
import sys
from pathlib import Path


def main(port_file, argv):
    from kuka_infra.deploy import run as deploy_run
    deploy_run.SPECS["pi05"].port_file = Path(port_file)
    services = deploy_run.PolicyServices
    deploy_run.PolicyServices = lambda log_dir, spec, fake_robot=False: services(log_dir, spec, fake=True,
                                                                                    fake_robot=True)
    sys.argv = ["deploy_policy"] + argv
    return deploy_run.main()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
