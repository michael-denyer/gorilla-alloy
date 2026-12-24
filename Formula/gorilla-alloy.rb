class GorillaAlloy < Formula
  desc "Bare-metal Metal 4 inference engine for Qwen4-35B-A3B on Apple Silicon"
  homepage "https://github.com/michael-denyer/gorilla-alloy"
  url "https://github.com/michael-denyer/gorilla-alloy/releases/download/v0.3.0/gorilla-alloy-0.3.0-arm64-macos.tar.gz"
  sha256 "28b0b2d9f5d7cf6dbf6b4d674dfeeab6c71534d690da302fc4da68deb897fc22"
  license "Apache-2.0"
  head "https://github.com/michael-denyer/gorilla-alloy.git", branch: "main"

  depends_on arch: :arm64
  depends_on macos: :golden_gate

  def install
    if build.head?
      system "make", "install", "PREFIX=#{prefix}"
    else
      bin.install "bin/gorilla-alloy"
      pkgshare.install "share/gorilla-alloy/gorilla-alloy.metallib"
      doc.install "LICENSE", "THIRD_PARTY_NOTICES", "README.md"
    end
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/gorilla-alloy --version")
    assert_match "gorilla-alloy serve", shell_output("#{bin}/gorilla-alloy --help 2>&1")
  end
end
