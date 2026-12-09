"""Stand-in for pyfri where it is not installed (offline PC, pytest): the enums, LBRClient and a
ClientApplication that never connects. Not a simulator: mocks override robotState() / robotCommand().

install() puts it in sys.modules as "pyfri" only if the real pyfri cannot be imported, so the same tests run
against the real bindings on the robot PC. Enum names follow pyfri 1.2.1 (FRI 1.16); the values are arbitrary.
"""
import enum
import sys

FRI_CLIENT_VERSION = "fake"


class ESessionState(enum.IntEnum):
    IDLE = 0
    MONITORING_WAIT = 1
    MONITORING_READY = 2
    COMMANDING_WAIT = 3
    COMMANDING_ACTIVE = 4


class EConnectionQuality(enum.IntEnum):
    POOR = 0
    FAIR = 1
    GOOD = 2
    EXCELLENT = 3


class EClientCommandMode(enum.IntEnum):
    NO_COMMAND_MODE = 0
    WRENCH = 1
    TORQUE = 2
    POSITION = 3
    JOINT_POSITION = 4
    CARTESIAN_POSE = 5


class EOverlayType(enum.IntEnum):
    NO_OVERLAY = 0
    JOINT = 1
    CARTESIAN = 2


class EControlMode(enum.IntEnum):
    POSITION_CONTROL_MODE = 0
    CART_IMP_CONTROL_MODE = 1
    JOINT_IMP_CONTROL_MODE = 2
    NO_CONTROL = 3


class EOperationMode(enum.IntEnum):
    TEST_MODE_1 = 0
    TEST_MODE_2 = 1
    AUTOMATIC_MODE = 2


class LBRClient:
    def __init__(self):
        pass

    def onStateChange(self, old_state, new_state):
        pass

    def monitor(self):
        pass

    def waitForCommand(self):
        pass

    def command(self):
        pass

    def robotState(self):
        raise NotImplementedError("fake_pyfri: the mock must provide robotState()")

    def robotCommand(self):
        raise NotImplementedError("fake_pyfri: the mock must provide robotCommand()")


class ClientApplication:
    def __init__(self, client):
        self.client = client

    def connect(self, port, host=None):
        return False

    def step(self):
        return False

    def disconnect(self):
        pass


def install():
    """The real pyfri if importable, else this module registered as pyfri."""
    try:
        import pyfri  # noqa: F401
    except ImportError:
        sys.modules["pyfri"] = sys.modules[__name__]
    return sys.modules["pyfri"]
