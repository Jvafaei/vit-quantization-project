"""Human-readable record of the settings used for a QAT run."""
import contextlib
import copy

from .cli import _build_parser, _print_quantization_parameter_table, _provided_dests


def save_training_parameter_table(path, argv):
    parser = _build_parser()
    args = copy.copy(parser.parse_args(argv))
    args.no_color = True
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write('Quantization parameters\n\n')
        stream.write('Configured scales are not final learned scales.\n\n')
        with contextlib.redirect_stdout(stream):
            _print_quantization_parameter_table(args, parser, _provided_dests(parser, argv))
    temporary.replace(path)
