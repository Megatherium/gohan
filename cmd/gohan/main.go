// Command gohan is the gohan CLI: a Go port of FreeHand's `freehand` command (microsoft/FreeHand, MIT license).
package main

import (
	"fmt"
	"os"
	"strings"

	"gohan/internal/runtime"

	"github.com/spf13/cobra"
)

type options struct {
	task        string
	json        bool
	cont        bool
	resume      *string
	fork        bool
	model       string
	effort      string
	provider    string
	apiBase     string
	apiKeyEnv   string
	showVersion bool
}

type exitError struct {
	code int
	msg  string
}

func (e *exitError) Error() string { return e.msg }

func main() {
	os.Exit(run(os.Args[1:]))
}

func fail(msg string) int {
	fmt.Fprintln(os.Stderr, msg)
	return 2
}

func (o *options) overrides(boundAPI bool) map[string]any {
	ov := map[string]any{}
	if o.model != "" {
		ov["model"] = o.model
	}
	if o.effort != "" {
		ov["reasoning_effort"] = o.effort
	}
	if boundAPI {
		if o.provider != "" {
			ov["provider"] = o.provider
		}
		if o.apiBase != "" {
			ov["api_base"] = o.apiBase
		}
		if o.apiKeyEnv != "" {
			ov["api_key_env"] = o.apiKeyEnv
		}
	}
	return ov
}

var subcommandNames = map[string]bool{
	"login": true, "logout": true, "status": true, "models": true, "check": true,
	"sessions": true, "doctor": true, "gc": true, "help": true, "version": true,
}

// normalizeArgs converts `--resume ID` (space-separated optional argument) into `--resume=ID` so pflag's
// NoOptDefVal handles bare `--resume`, `--resume ID`, and `--resume=ID` uniformly.
func normalizeArgs(argv []string) []string {
	out := make([]string, 0, len(argv))
	for i := 0; i < len(argv); i++ {
		arg := argv[i]
		if arg == "--" {
			out = append(out, argv[i:]...)
			break
		}
		if arg == "--resume" && i+1 < len(argv) && !strings.HasPrefix(argv[i+1], "-") && !subcommandNames[argv[i+1]] {
			out = append(out, "--resume="+argv[i+1])
			i++
			continue
		}
		out = append(out, arg)
	}
	return out
}

func newRootCmd() *cobra.Command {
	var o options
	var resumeVal string
	var printTask string

	rootCmd := &cobra.Command{
		Use:   "gohan [options] [MESSAGE]",
		Short: "FreeHand in Go — an agent harness that leaves decisions to the model",
		Long: `gohan [options] [MESSAGE]        interactive session in this directory
gohan -p TASK | -p - | --json    headless: activity on stderr, the final summary on stdout
gohan -c, --resume [ID]          continue the last session here (or a picked one)`,
		SilenceUsage:  true,
		SilenceErrors: true,
		Args:          cobra.ArbitraryArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if o.showVersion {
				fmt.Println("gohan " + runtime.Version + " (FreeHand port)")
				return nil
			}
			if cmd.Flags().Changed("resume") {
				v := resumeVal
				o.resume = &v
			}
			printChanged := cmd.Flags().Changed("print")
			message := ""
			if len(args) > 0 {
				if len(args) > 1 {
					return &exitError{code: 2, msg: fmt.Sprintf("unexpected extra arguments: %s", strings.Join(args[1:], " "))}
				}
				message = args[0]
			}
			if printChanged && message != "" {
				return &exitError{code: 2, msg: fmt.Sprintf("give the task once: after -p, or as %q without -p", message)}
			}
			cwd, _ := os.Getwd()
			if printChanged {
				o.task = printTask
				if rc := runPrint(o.task, cwd, &o); rc != 0 {
					return &exitError{code: rc}
				}
				return nil
			}
			if message != "" {
				o.task = message
			}
			if rc := runInteractive(cwd, &o); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}

	rootCmd.CompletionOptions.DisableDefaultCmd = true
	f := rootCmd.Flags()
	f.StringVarP(&printTask, "print", "p", "", "run one task headlessly (`-` reads standard input)")
	f.BoolVar(&o.json, "json", false, "emit one JSON event per line on stdout (with -p)")
	f.BoolVarP(&o.cont, "continue", "c", false, "continue the latest session in this directory")
	f.StringVar(&resumeVal, "resume", "", "resume a session by ID prefix (or pick interactively)")
	f.Lookup("resume").NoOptDefVal = ""
	f.BoolVar(&o.fork, "fork", false, "fork the resumed session into a new copy")
	f.BoolVar(&o.fork, "fork-session", false, "alias for --fork")
	_ = f.MarkHidden("fork-session")
	f.StringVar(&o.model, "model", "", "model slug")
	f.StringVar(&o.effort, "effort", "", "reasoning effort: none|low|medium|high|xhigh|max")
	f.StringVar(&o.provider, "provider", "", "provider: openai-responses|anthropic|openai-chat")
	f.StringVar(&o.apiBase, "api-base", "", "API base URL")
	f.StringVar(&o.apiKeyEnv, "api-key-env", "", "environment variable holding the API key")
	f.BoolVar(&o.showVersion, "version", false, "print version and exit")

	rootCmd.AddCommand(
		newLoginCmd(),
		newLogoutCmd(),
		newStatusCmd(),
		newModelsCmd(),
		newCheckCmd(),
		newSessionsCmd(),
		newDoctorCmd(),
		newGCCmd(),
		newVersionCmd(),
	)
	return rootCmd
}

func run(argv []string) int {
	rootCmd := newRootCmd()
	rootCmd.SetArgs(normalizeArgs(argv))
	err := rootCmd.Execute()
	if err == nil {
		return 0
	}
	if ee, ok := err.(*exitError); ok {
		if ee.msg != "" {
			fmt.Fprintln(os.Stderr, ee.msg)
		}
		return ee.code
	}
	fmt.Fprintln(os.Stderr, err.Error())
	return 2
}
