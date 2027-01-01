import {Link as RLink,NavLink as RNavLink,useNavigate,useLocation} from 'react-router-dom';
// Preview frames treat any real href as an external site, so inside them links carry no href.
const framed=window.self!==window.top||!['http:','https:','file:'].includes(location.protocol);
function Plain({to,className,onClick,children,end,...rest}){const go=useNavigate(),active=useLocation().pathname===to;
 const run=e=>{onClick?.(e);go(to)};
 return <a {...rest} role="link" tabIndex={0} aria-current={active?'page':undefined} className={'cursor-pointer '+(typeof className==='function'?className({isActive:active}):className??'')} onClick={run} onKeyDown={e=>e.key==='Enter'&&run(e)}>{children}</a>}
export const Link=framed?Plain:RLink;
export const NavLink=framed?Plain:RNavLink;
