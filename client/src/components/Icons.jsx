const base = {
  width: '1em',
  height: '1em',
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 2,
  strokeLinecap: 'round',
  strokeLinejoin: 'round',
  'aria-hidden': true,
  focusable: false,
};

const make = (children) =>
  function Icon(props) {
    return (
      <svg {...base} {...props}>
        {children}
      </svg>
    );
  };

export const MenuIcon = make(<path d="M4 6h16M4 12h16M4 18h16" />);
export const CloseIcon = make(<path d="M6 6l12 12M18 6L6 18" />);
export const PhoneIcon = make(
  <>
    <rect x="7" y="2" width="10" height="20" rx="2" />
    <path d="M11 18h2" />
  </>
);
export const ImagePlusIcon = make(
  <>
    <path d="M14 4H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8" />
    <path d="M4 16l4-4 3 3 2-2 3 3" />
    <path d="M18 2v6M15 5h6" />
  </>
);
export const SendIcon = make(<path d="M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z" />);
export const BookIcon = make(
  <>
    <path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2V5z" />
    <path d="M4 21h15" />
  </>
);
export const DownloadIcon = make(
  <>
    <path d="M12 3v12M7 10l5 5 5-5" />
    <path d="M4 20h16" />
  </>
);
export const ArrowLeftIcon = make(<path d="M15 5l-7 7 7 7" />);
export const ArrowRightIcon = make(<path d="M9 5l7 7-7 7" />);
export const LogoutIcon = make(
  <>
    <path d="M9 4H5a1 1 0 0 0-1 1v14a1 1 0 0 0 1 1h4" />
    <path d="M16 8l4 4-4 4M20 12H9" />
  </>
);
export const LoginIcon = make(
  <>
    <path d="M15 4h4a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1h-4" />
    <path d="M8 8l-4 4 4 4M4 12h11" />
  </>
);
export const CheckIcon = make(<path d="M5 12l5 5 9-10" />);
