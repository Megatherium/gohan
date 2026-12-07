package auth

import (
	"net"
	"os"
)

func stat(p string) (os.FileInfo, error) { return os.Stat(p) }

func netListen(network, addr string) (net.Listener, error) { return net.Listen(network, addr) }
