import os

from conan import ConanFile
from conan.tools.build import can_run
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout


class NablaNetTestPackageConan(ConanFile):
    settings = "os", "compiler", "build_type", "arch"
    generators = "CMakeDeps", "CMakeToolchain"
    test_type = "explicit"

    def requirements(self):
        self.requires(self.tested_reference_str)

    def layout(self):
        cmake_layout(self)

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def test(self):
        package = self.dependencies["nablanet"].package_folder
        for name in ("DATASET_CREDITS.md", "data/manifest.json", "data/NOTICE.txt"):
            if not os.path.isfile(os.path.join(package, "share", "licenses", "NablaNet", name)):
                raise RuntimeError(f"Missing packaged dataset notice or manifest: {name}")
        if can_run(self):
            executable = os.path.join(self.cpp.build.bindir, "nablanet_test_package")
            self.run(executable, env="conanrun")
