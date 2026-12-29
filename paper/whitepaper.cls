%%%%%%%%%
% Clean Academic White Paper Class (derived from DeepMind CC BY-SA 4.0 template;
% all corporate logos, addresses, and internal watermarks removed for academic MIT/MGH submission).
%%%%%%%%%

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{whitepaper}

\RequirePackage{xifthen}
\newboolean{nonumbering}
\DeclareOption{nonumbering}{\setboolean{nonumbering}{true}}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{extarticle}}
\ProcessOptions
\LoadClass{extarticle}

%%======== Packages ========
\AtEndOfClass{\RequirePackage[tracking=smallcaps]{microtype}}
\RequirePackage[utf8]{inputenc}
\RequirePackage[english]{babel}
\RequirePackage{amsthm, amsmath, amsfonts, amssymb}
\RequirePackage{cmap}
\RequirePackage[T1]{fontenc}
\RequirePackage{url}
\RequirePackage[colorlinks=true, allcolors=NavyBlue]{hyperref}
\RequirePackage{pifont}
\RequirePackage[dvipsnames]{xcolor}
\RequirePackage{textcomp}
\RequirePackage{graphicx}
\RequirePackage{colortbl}
\RequirePackage{booktabs}
\RequirePackage{changepage}
\RequirePackage{enumitem}
\RequirePackage{tabularx}
\RequirePackage{datetime}
\RequirePackage{fancyhdr}
\RequirePackage{lastpage}
\RequirePackage[explicit]{titlesec}
\RequirePackage{caption}
\RequirePackage{needspace}

\setlist[itemize]{noitemsep, topsep=3pt}
\setlist[enumerate]{noitemsep, topsep=3pt}

%%======== Typography (XCharter + newtxmath, clean white-paper aesthetic) ========
\RequirePackage{XCharter}
\RequirePackage[xcharter,bigdelims,vvarbb]{newtxmath}
\RequirePackage[scaled=1.05]{zlmtt}

%%======== Margins ========
\RequirePackage[left=2.2cm, right=2.2cm, top=2.6cm, bottom=2.6cm, headheight=28pt, headsep=16pt, a4paper]{geometry}
\setlength{\columnsep}{15pt}
\setlength{\parskip}{0.45\baselineskip}

\newcommand{\headerfont}{\normalfont\sffamily\fontsize{8}{10}\selectfont\color{gray}}
\newcommand{\titlefont}{\color{black}\normalfont\bfseries\fontsize{19}{22}\selectfont}
\newcommand{\absfont}{\normalfont\linespread{1.18}\fontsize{9.8}{12}\selectfont}
\newcommand{\keywordsfont}{\itshape\linespread{1.15}\fontsize{9.5}{11.5}\selectfont}
\newcommand{\footerfont}{\color{gray}\normalfont\sffamily\fontsize{8}{10}\selectfont}
\newcommand{\headingfont}{\color{black}\bfseries\fontsize{12.5}{14}\selectfont}

\newcommand{\keywords}[1]{\def\@keywords{#1}}
\newtoks\correspondingauthor
\newtoks\paperurl
\newtoks\headerlabel
\newdateformat{monthyeardate}{\THEYEAR-\THEMONTH-\THEDAY}

\setcounter{secnumdepth}{3}
\ifthenelse{\boolean{nonumbering}}{\setcounter{secnumdepth}{0}}{}

%%======== Authors & Affiliations ========
\RequirePackage{authblk}
\setcounter{Maxaffil}{0}
\setlength{\affilsep}{0.25em}
\renewcommand\Authfont{\normalfont\bfseries\fontsize{9.5}{13}\selectfont}
\renewcommand\Affilfont{\normalfont\fontsize{8.5}{10.5}\selectfont\color{black!75}}
\makeatletter
\renewcommand\AB@affilsepx{, \protect\Affilfont}
\makeatother
\renewcommand\Authands{ and }

%%======== Headers & Footers ========
\pagestyle{fancy}
\fancypagestyle{firststyle}{
  \fancyhead[L]{\headerfont \ifdefined\headerlabel \the\headerlabel \else Preprint \fi}
  \fancyhead[C]{}
  \fancyhead[R]{\footerfont\itshape\monthyeardate\today}
  \fancyfoot[L]{
    \ifdefined\correspondingauthor
      \if\relax\the\correspondingauthor\relax \else
        \footerfont\itshape Corresponding author(s): \the\correspondingauthor
      \fi
    \fi
  }
  \fancyfoot[C]{}
  \fancyfoot[R]{\footerfont Page \thepage{} of \pageref{LastPage}}
}

\fancyhead[L,R]{}
\makeatletter
\fancyhead[C]{\headerfont \@title}
\makeatother
\fancyfoot[L]{}
\fancyfoot[C]{}
\fancyfoot[R]{\footerfont \thepage{} / \pageref{LastPage}}

\renewcommand{\headrulewidth}{0.5pt}
\renewcommand{\footrulewidth}{0.5pt}
\let\DefaultHeadRule\headrule
\let\DefaultFootRule\footrule
\renewcommand{\headrule}{\color{gray!50}\DefaultHeadRule}
\renewcommand{\footrule}{\color{gray!50}\DefaultFootRule}

%%======== Abstract ========
\def\xabstract{abstract}
\long\def\abstract#1\end#2{\def\two{#2}\ifx\two\xabstract
  \long\gdef\theabstract{\ignorespaces#1}
  \def\go{\end{abstract}}\else
  \gdef\theabstract{BADLY FORMED ABSTRACT}\let\go\relax\fi\go}

\makeatletter
\newcommand{\abscontent}{
  \noindent\fcolorbox{gray!25}{gray!6}{%
    \parbox{\dimexpr\linewidth-2\fboxsep-2\fboxrule}{%
      \vspace{4pt}
      {\bfseries\sffamily\fontsize{9.5}{11}\selectfont Abstract\par\vspace{4pt}}
      {\absfont \theabstract\par}
      \@ifundefined{@keywords}{}{\vspace{6pt}\noindent{\keywordsfont \textbf{Keywords:} \@keywords}}
      \vspace{4pt}
    }%
  }
}

\renewcommand{\maketitle}{%
  \bgroup\setlength{\parindent}{0pt}
  \begin{flushleft}
    {\raggedright \titlefont \@title\par}
    \vskip10pt
    {\raggedright \@author\par}
    \vskip14pt
  \end{flushleft}
  \egroup
  {\abscontent}
  \vskip12pt
  \thispagestyle{firststyle}
}
\makeatother

%%======== Section & Nature-style Pipe Captions ========
\titleformat{\section}{\large\bfseries\headingfont}{\thesection.}{0.5em}{#1}[]
\titleformat{name=\section,numberless}{\large\bfseries\headingfont}{}{0em}{#1}[]
\titleformat{\subsection}{\bfseries\fontsize{10.8}{13}\selectfont}{\thesubsection.}{0.5em}{#1}[]
\titleformat{\subsubsection}{\bfseries\itshape}{\thesubsubsection.}{0.5em}{#1}[]

\titlespacing*{\section}{0pc}{2.6ex plus3pt minus2pt}{4pt}
\titlespacing*{\subsection}{0pc}{2.0ex plus2pt minus1.5pt}{2pt}
\titlespacing*{\subsubsection}{0pc}{1.6ex plus2pt minus1pt}{1pt}

\DeclareCaptionLabelSeparator{pipe}{\textbf{ $\vert$ }}
\captionsetup{
  labelfont={bf,sf,small},
  textfont={small},
  figurename=Figure,
  tablename=Table,
  labelsep=pipe,
  singlelinecheck=off
}
