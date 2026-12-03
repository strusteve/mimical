from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text


class Terminal:

    def __init__(self, enabled=True):

        self.enabled = enabled
        self.console = Console()

    def info(self, message):

        if self.enabled:
            self.console.print("[bold cyan]Mimical[/bold cyan]",
                               Text(str(message)))

    def success(self, message):

        if self.enabled:
            self.console.print("[bold green]Mimical[/bold green]",
                               Text(str(message)))

    def warning(self, message):

        if self.enabled:
            self.console.print("[bold yellow]Mimical[/bold yellow]",
                               Text(str(message)))

    def error(self, message):

        if self.enabled:
            self.console.print("[bold red]Mimical[/bold red]",
                               Text(str(message)))

    def section(self, title, entries):

        if not self.enabled:
            return

        table = Table.grid(padding=(0, 2))

        table.add_column(style="dim")
        table.add_column()

        for key, value in entries.items():
            table.add_row(Text(str(key)),
                          Text(str(value)))

        self.console.print(Panel(table,
                                 title=Text(str(title),
                                            style="bold cyan"),
                                 title_align="left",
                                 border_style="cyan",
                                 expand=False))
